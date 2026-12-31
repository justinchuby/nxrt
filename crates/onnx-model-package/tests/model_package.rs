use std::path::{Path, PathBuf};

use onnx_model_package::{
    HostTrust, ModelPackage, PackageError, SelectionRequest, recognize_model_package_manifest,
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn fixture_canonical(name: &str) -> PathBuf {
    fixture(name).canonicalize().unwrap()
}

#[test]
fn manifest_probe_keeps_malformed_json_distinct_from_an_unrelated_document() {
    assert!(
        recognize_model_package_manifest(br#"{"schema_version":"1.0","components":{}}"#).unwrap()
    );
    assert!(
        !recognize_model_package_manifest(br#"{"schema_version":"1.0","features":{}}"#).unwrap()
    );
    assert!(
        recognize_model_package_manifest(br#"{"schema_version":"1.0","components":{}};"#).is_err()
    );
}

#[test]
fn parses_valid_manifest_and_accepts_newer_minor_version() {
    let package = ModelPackage::open(fixture("valid-package")).unwrap();
    assert_eq!(package.manifest().schema_version, "1.7");
    assert_eq!(package.manifest().package_name.as_deref(), Some("tiny"));
    package.validate().unwrap();
}

#[test]
fn missing_required_field_is_an_error() {
    let error = ModelPackage::open(fixture("missing-required")).unwrap_err();
    assert!(matches!(error, PackageError::Json { .. }));
    assert!(error.to_string().contains("schema_version"));
}

#[test]
fn unsupported_major_version_is_an_error() {
    let error = ModelPackage::open(fixture("unsupported-version")).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported package schema major")
    );
}

#[test]
fn unknown_named_variant_is_an_error() {
    let package = ModelPackage::open(fixture("valid-package")).unwrap();
    let error = package
        .select("model", &SelectionRequest::named("missing"))
        .unwrap_err();
    assert!(matches!(error, PackageError::UnknownVariant { .. }));
}

#[test]
fn selection_matches_execution_provider_and_precision_in_manifest_order() {
    let package = ModelPackage::open(fixture("valid-package")).unwrap();
    let selected = package
        .select(
            "model",
            &SelectionRequest {
                execution_provider: Some("CPUExecutionProvider".to_string()),
                precision: Some("float16".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(selected.variant_name, "cpu-fp16");
    assert_eq!(
        selected.model_path,
        fixture_canonical("valid-package").join("cpu-fp16/model.onnx.textproto")
    );
}

#[test]
fn execution_provider_boundary_does_not_fall_back_to_wrong_provider() {
    let package = ModelPackage::open(fixture("valid-package")).unwrap();
    let error = package
        .select(
            "model",
            &SelectionRequest::for_execution_provider("QNNExecutionProvider"),
        )
        .unwrap_err();
    assert!(matches!(error, PackageError::NoMatchingVariant { .. }));
}

#[test]
fn resolves_shared_tokenizer_directory() {
    let package = ModelPackage::open(fixture("valid-package")).unwrap();
    let selected = package
        .select("model", &SelectionRequest::named("cpu-fp32"))
        .unwrap();
    assert_eq!(
        selected.tokenizer_directory,
        Some(
            fixture_canonical("valid-package")
                .join("shared_assets")
                .join(format!("sha256-{}", "a".repeat(64)))
        )
    );
}

#[test]
fn validation_rejects_missing_referenced_file() {
    let package = ModelPackage::open(fixture("missing-model")).unwrap();
    let error = package.validate().unwrap_err();
    assert!(error.to_string().contains("referenced path does not exist"));
    assert!(error.to_string().contains("model.onnx"));
}

// ---------------------------------------------------------------------------
// Path-confinement / traversal security tests (issue #54, PR #322).
//
// The manifest is UNTRUSTED input: nothing inside it may cause a read outside
// the package root. These tests fail against the pre-fix code and pass after
// the confinement fixes.
// ---------------------------------------------------------------------------

use std::fs;

/// A unique, freshly emptied scratch directory under the crate's target dir
/// (never `/tmp`). `CARGO_TARGET_TMPDIR` lives inside the workspace target.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    // Bazel supplies a relative path. Symlink targets must resolve from the link's parent.
    dir.canonicalize().unwrap()
}

fn write(path: &Path, contents: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, contents).unwrap();
}

/// Build a single-variant package whose `model_file` (relative to the `cpu`
/// variant directory) is exactly `model_file`, with the declared `layout`.
fn build_package(root: &Path, layout: &str, model_file: &str) {
    let manifest = format!(
        r#"{{
  "schema_version": "1.0",
  "layout": "{layout}",
  "components": {{
    "model": {{
      "component_name": "model",
      "variants": {{
        "cpu": {{
          "variant_directory": "cpu",
          "ep": "CPUExecutionProvider",
          "executor_info": {{ "ort": {{ "model_file": "{model_file}" }} }}
        }}
      }}
    }}
  }}
}}"#
    );
    write(&root.join("manifest.json"), &manifest);
    fs::create_dir_all(root.join("cpu")).unwrap();
}

#[test]
fn installed_layout_absolute_model_file_is_rejected_by_default() {
    // Vulnerability #1: an untrusted manifest declaring `installed` layout must
    // NOT be able to read an absolute host path such as `/etc/passwd`.
    let root = scratch("installed-absolute");
    build_package(&root, "installed", "/etc/passwd");
    let package = ModelPackage::open(&root).unwrap();
    let error = package.validate().unwrap_err();
    assert!(
        matches!(error, PackageError::Invalid(_)),
        "expected confinement rejection, got: {error:?}"
    );
}

#[test]
fn installed_layout_parent_traversal_is_rejected_by_default() {
    // `installed` layout must not grant `..` escape from manifest content alone.
    let outside = scratch("installed-parent-outside");
    write(&outside.join("secret.onnx"), "secret");
    let root = outside.join("pkg");
    build_package(&root, "installed", "../../secret.onnx");
    let package = ModelPackage::open(&root).unwrap();
    let error = package.validate().unwrap_err();
    assert!(matches!(error, PackageError::Invalid(_)), "{error:?}");
}

#[test]
fn installed_layout_escape_requires_explicit_host_trust() {
    // Positive/negative control for the caller-supplied trust gate: the SAME
    // package escapes the root only when the host explicitly opts in.
    let base = scratch("installed-trust-gate");
    write(&base.join("outside/model.onnx"), "model-bytes");
    let root = base.join("pkg");
    build_package(&root, "installed", "../../outside/model.onnx");

    // Default (untrusted) open confines and rejects the escape.
    let confined = ModelPackage::open(&root).unwrap();
    assert!(confined.validate().is_err());

    // A trusted host may opt in to installed-layout escapes.
    let trusted = ModelPackage::open_with_trust(&root, HostTrust::AllowInstalledLayout).unwrap();
    let selected = trusted
        .select("model", &SelectionRequest::named("cpu"))
        .expect("trusted installed layout should resolve the escaped path");
    assert!(selected.model_path.ends_with("outside/model.onnx"));
}

#[test]
fn portable_absolute_reference_is_rejected() {
    let root = scratch("portable-absolute");
    build_package(&root, "portable", "/etc/passwd");
    let package = ModelPackage::open(&root).unwrap();
    assert!(package.validate().is_err());
}

#[test]
fn portable_parent_traversal_is_rejected() {
    let outside = scratch("portable-parent-outside");
    write(&outside.join("secret.onnx"), "secret");
    let root = outside.join("pkg");
    build_package(&root, "portable", "../../secret.onnx");
    let package = ModelPackage::open(&root).unwrap();
    assert!(package.validate().is_err());
}

#[test]
fn confined_package_built_at_runtime_still_loads() {
    // Positive control: a legitimate confined package loads successfully.
    let root = scratch("confined-positive");
    build_package(&root, "portable", "model.onnx");
    write(&root.join("cpu/model.onnx"), "model-bytes");
    let package = ModelPackage::open(&root).unwrap();
    package.validate().unwrap();
    let selected = package
        .select("model", &SelectionRequest::named("cpu"))
        .unwrap();
    assert!(selected.model_path.ends_with("cpu/model.onnx"));
}

#[cfg(unix)]
#[test]
fn symlinked_model_file_escaping_root_is_rejected() {
    // Vulnerability #1 (symlink variant): a symlink INSIDE the package pointing
    // OUTSIDE the root must be rejected via canonicalization.
    use std::os::unix::fs::symlink;

    let base = scratch("symlink-model-escape");
    write(&base.join("outside/secret.onnx"), "secret");
    let root = base.join("pkg");
    build_package(&root, "portable", "model.onnx");
    symlink(
        base.join("outside/secret.onnx"),
        root.join("cpu/model.onnx"),
    )
    .unwrap();

    let package = ModelPackage::open(&root).unwrap();
    let error = package.validate().unwrap_err();
    assert!(
        error.to_string().contains("resolves outside package root"),
        "expected confinement error, got: {error}"
    );
}

#[cfg(unix)]
#[test]
fn symlinked_external_component_json_escaping_root_is_rejected() {
    // Vulnerability #2: the implicit `component.json` under an external
    // component directory must pass the same confinement check. A symlinked
    // component.json pointing outside the root must be rejected.
    use std::os::unix::fs::symlink;

    let base = scratch("symlink-component-escape");
    // A structurally valid component definition placed outside the package.
    write(
        &base.join("outside/evil.json"),
        r#"{
  "component_name": "model",
  "variants": {
    "cpu": {
      "variant_directory": "cpu",
      "ep": "CPUExecutionProvider",
      "executor_info": { "ort": { "model_file": "model.onnx" } }
    }
  }
}"#,
    );

    let root = base.join("pkg");
    let manifest = r#"{
  "schema_version": "1.0",
  "layout": "portable",
  "components": { "model": "component-dir" }
}"#;
    write(&root.join("manifest.json"), manifest);
    fs::create_dir_all(root.join("component-dir")).unwrap();
    fs::create_dir_all(root.join("cpu")).unwrap();
    write(&root.join("cpu/model.onnx"), "model-bytes");
    // The component.json is a symlink escaping the package root.
    symlink(
        base.join("outside/evil.json"),
        root.join("component-dir/component.json"),
    )
    .unwrap();

    let package = ModelPackage::open(&root).unwrap();
    let error = package.validate().unwrap_err();
    assert!(
        error.to_string().contains("resolves outside package root"),
        "expected confinement error for symlinked component.json, got: {error}"
    );
}

#[cfg(unix)]
#[test]
fn confined_external_component_json_loads() {
    // Positive control for vuln #2 fix: a legitimate in-root component.json
    // loads normally (no false positive from the confinement check).
    let root = scratch("confined-external-component");
    let manifest = r#"{
  "schema_version": "1.0",
  "layout": "portable",
  "components": { "model": "component-dir" }
}"#;
    write(&root.join("manifest.json"), manifest);
    write(
        &root.join("component-dir/component.json"),
        r#"{
  "component_name": "model",
  "variants": {
    "cpu": {
      "variant_directory": "cpu",
      "ep": "CPUExecutionProvider",
      "executor_info": { "ort": { "model_file": "model.onnx" } }
    }
  }
}"#,
    );
    fs::create_dir_all(root.join("cpu")).unwrap();
    write(&root.join("cpu/model.onnx"), "model-bytes");

    let package = ModelPackage::open(&root).unwrap();
    package.validate().unwrap();
}

#[cfg(unix)]
#[test]
fn package_under_symlinked_root_still_loads() {
    // The package root itself may live under a symlinked directory (e.g. a
    // temp dir). Canonicalizing the root must not spuriously reject in-root
    // references (macOS /tmp -> /private/tmp analogue).
    use std::os::unix::fs::symlink;

    let base = scratch("symlinked-root");
    let real = base.join("real-pkg");
    build_package(&real, "portable", "model.onnx");
    write(&real.join("cpu/model.onnx"), "model-bytes");
    let link = base.join("linked-pkg");
    symlink(&real, &link).unwrap();

    let package = ModelPackage::open(&link).unwrap();
    package.validate().unwrap();
}

#[test]
fn remote_index_and_local_package_select_the_same_authored_variant() {
    use onnx_model_package::{ComponentReference, Manifest};
    let index: Manifest = serde_json::from_slice(
        &std::fs::read(fixture("valid-package").join("manifest.json")).unwrap(),
    )
    .unwrap();
    let name = index.model_component_name().unwrap();
    assert_eq!(name, "model");
    let ComponentReference::Inline(component) = &index.components[name] else {
        panic!("fixture inline component")
    };
    component.validate_index(name).unwrap();
    for request in [
        SelectionRequest::named("cpu-fp16"),
        SelectionRequest::for_execution_provider("CUDAExecutionProvider"),
        SelectionRequest::default(),
    ] {
        let (selected, _) = component.select_variant(&request).unwrap();
        let local = ModelPackage::open(fixture("valid-package"))
            .unwrap()
            .select(name, &request)
            .unwrap();
        assert_eq!(selected, local.variant_name);
    }
    assert!(
        component
            .select_variant(&SelectionRequest::named("unpublished-quant"))
            .is_err()
    );
}

#[test]
fn portable_download_index_paths_share_asset_rules_without_allowing_escape() {
    use onnx_model_package::Manifest;
    let mut index: Manifest = serde_json::from_slice(
        &std::fs::read(fixture("valid-package").join("manifest.json")).unwrap(),
    )
    .unwrap();
    let digest = "a".repeat(64);
    let reference = format!("sha256:{digest}/tokenizer.json");
    assert_eq!(
        index.portable_reference(&reference).unwrap(),
        PathBuf::from(format!("shared_assets/sha256-{digest}/tokenizer.json"))
    );
    assert_eq!(index.portable_reference(".").unwrap(), PathBuf::new());
    for path in [
        "../outside",
        "/outside",
        "C:/outside",
        "x\\outside",
        "x\nfile",
    ] {
        assert!(index.portable_reference(path).is_err(), "{path:?}");
    }
    assert!(
        index
            .portable_reference(&format!("sha256:{digest}/../../../outside"))
            .is_err()
    );
    index
        .shared_assets
        .insert(format!("sha256:{digest}"), "assets/tokenizer".into());
    assert_eq!(
        index.portable_reference(&reference).unwrap(),
        PathBuf::from("assets/tokenizer/tokenizer.json")
    );
    index
        .shared_assets
        .insert(format!("sha256:{digest}"), "../outside".into());
    assert!(index.portable_reference(&reference).is_err());
}

#[test]
fn prepared_plans_require_exact_targets_and_independent_host_approval() {
    use onnx_model_package::{PreparedArtifact, PreparedSelection, PreparedTarget};
    let dir = scratch("prepared-target");
    let target = PreparedTarget {
        graph: "graph-1".into(),
        weights: "weights-1".into(),
        profile: onnx_model_package::PreparedProfile {
            semantics: "full-attention-v1".into(),
            provider_abi: "ep-1".into(),
            compiler_abi: "compiler-1".into(),
            runtime_abi: "runtime-1".into(),
            device: "target-1".into(),
            precision: "fp32".into(),
            shape: "1x16".into(),
            capacity: "64".into(),
            options: "default".into(),
        },
    };
    let candidate = PreparedArtifact {
        target: target.clone(),
        file: "compiled.bin".into(),
    };
    let manifest = |plans: Vec<PreparedArtifact>| {
        let doc = serde_json::json!({"schema_version":"1.0","components":{"model":{
            "component_name":"model","variants":{"portable":{"variant_directory":"cpu",
            "executor_info":{"nxrt":{"model_file":"model.onnx","prepared_v1":plans}}}}
        }}});
        write(&dir.join("manifest.json"), &doc.to_string());
        ModelPackage::open(&dir).unwrap()
    };
    write(&dir.join("cpu/model.onnx"), "portable");
    let select = |p: &ModelPackage| p.select("model", &SelectionRequest::default()).unwrap();
    let package = manifest(vec![candidate.clone()]);
    let index = package
        .select_index("model", &SelectionRequest::default())
        .unwrap();
    assert!(
        package.validate().is_err(),
        "full validation needs even unselected files"
    );
    let original = serde_json::to_value(&target).unwrap();
    assert_eq!(original.as_object().unwrap().len(), 11);
    assert_eq!(original["semantics"], "full-attention-v1");
    let mut unknown = original.clone();
    unknown["unrecognized"] = "future".into();
    assert!(serde_json::from_value::<PreparedTarget>(unknown).is_err());
    let candidates = index.prepared_candidates(&target.profile).unwrap();
    assert!(candidates.contains_stage(&target.graph, &target.weights));
    assert!(!candidates.contains_graph("graph-2"));
    assert!(!candidates.contains_stage(&target.graph, "wrong"));
    let mut invalid = target.profile.clone();
    invalid.options = " ".into();
    assert!(index.prepared_candidates(&invalid).is_err());
    for key in original.as_object().unwrap().keys() {
        let mut missing = original.clone();
        missing.as_object_mut().unwrap().remove(key);
        assert!(serde_json::from_value::<PreparedTarget>(missing).is_err());
        let mut edited = original.clone();
        edited[key] = "incompatible".into();
        let other: PreparedTarget = serde_json::from_value(edited).unwrap();
        assert_eq!(
            index
                .prepared_candidates(&other.profile)
                .unwrap()
                .contains_graph(&other.graph),
            key == "weights",
            "{key}"
        );
        assert_eq!(
            index
                .load_prepared(&other, 4, |_, _| panic!("unmatched plan read"))
                .unwrap(),
            PreparedSelection::Incompatible,
            "{key}"
        );
    }
    assert_eq!(fs::read(select(&package).model_path).unwrap(), b"portable");
    assert!(
        index.load_prepared(&target, 4, |_, _| true).is_err(),
        "selected file missing"
    );
    let path = dir.join("cpu/compiled.bin");
    write(&path, "plan");
    package.validate().unwrap();
    assert!(
        index
            .load_prepared(&target, 3, |_, _| panic!("oversized artifact offered"))
            .is_err()
    );
    let verify = |profile: &PreparedTarget, bytes: &[u8]| *profile == target && bytes == b"plan";
    let admitted = index.load_prepared(&target, 4, verify).unwrap();
    write(&path, "oops");
    assert_eq!(admitted, PreparedSelection::Admitted(b"plan".to_vec()));
    assert!(
        index
            .load_prepared(&target, 4, verify)
            .unwrap_err()
            .to_string()
            .contains("host rejected")
    );
    // Different weight sets may legitimately share the same graph.
    // Only the exact target's file exists, last in manifest order.
    let mut sibling = candidate.clone();
    sibling.target.graph = "graph-2".into();
    sibling.file = "absent-stage.bin".into();
    let mut other = candidate.clone();
    other.target.weights = "weights-2".into();
    other.file = "absent-weights.bin".into();
    let multi = manifest(vec![sibling, other, candidate.clone()]);
    let index = multi
        .select_index("model", &SelectionRequest::default())
        .unwrap();
    let candidates = index.prepared_candidates(&target.profile).unwrap();
    assert!(candidates.contains_graph(&target.graph));
    assert!(candidates.contains_graph("graph-2"));
    write(&path, "plan");
    assert_eq!(index.load_prepared(&target, 4, verify).unwrap(), admitted);
    let duplicated = manifest(vec![candidate.clone(), candidate]);
    let index = duplicated
        .select_index("model", &SelectionRequest::default())
        .unwrap();
    assert!(
        index
            .load_prepared(&target, 4, verify)
            .unwrap_err()
            .to_string()
            .contains("ambiguous")
    );
    assert!(index.prepared_candidates(&target.profile).is_err());
    let empty = manifest(vec![]);
    let index = empty
        .select_index("model", &SelectionRequest::default())
        .unwrap();
    assert!(
        index
            .prepared_candidates(&target.profile)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        index.load_prepared(&target, 4, verify).unwrap(),
        PreparedSelection::Absent
    );
}

// Opt in to the disk cost and the independent reader dependency. Unlike a
// forced ZIP64 header on a tiny member this exercises both 64-bit sizes and
// a second local header beyond 4 GiB.
#[test]
#[ignore = "requires the platform ZIP extractor"]
fn system_zip_extracts_aligned_package() {
    use onnx_model_package::archive::PackageWriter;
    use std::process::Command;
    let dir = scratch("system-zip");
    let path = dir.join("model.nxrtpackage");
    let weights = [42u8; 8193];
    PackageWriter::new(fs::File::create_new(&path).unwrap())
        .add_file("assets/weights.bin", weights.len() as u64, &weights[..])
        .unwrap()
        .add_file("inference_metadata.json", 2, &b"{}"[..])
        .unwrap()
        .finish()
        .unwrap();
    fs::rename(path, dir.join("model.zip")).unwrap();
    let extract = |tool: &str, args: &[&str]| {
        let result = Command::new(tool)
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(result.status.success(), "{tool}: {result:?}");
        let out = dir.join("out");
        assert_eq!(fs::read(out.join("assets/weights.bin")).unwrap(), weights);
        assert_eq!(
            fs::read(out.join("inference_metadata.json")).unwrap(),
            b"{}"
        );
        fs::remove_dir_all(out).unwrap();
    };
    #[cfg(windows)]
    extract(
        "powershell.exe",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Expand-Archive -LiteralPath model.zip -DestinationPath out -ErrorAction Stop",
        ],
    );
    #[cfg(not(windows))]
    extract("unzip", &["-q", "model.zip", "-d", "out"]);
    #[cfg(target_os = "macos")]
    extract("ditto", &["-x", "-k", "model.zip", "out"]);
}

#[test]
#[ignore = "requires Python 3 and >4 GiB free scratch space"]
fn zip64_large_payload_and_offset_interoperate() {
    use onnx_model_package::archive::{Limits, PackageArchive, PackageWriter};
    use std::io::{self, Read};
    const LEN: u64 = (1 << 32) + 33;
    let path = scratch("large-offset").join("large.nxrtpackage");
    let file = fs::File::create_new(&path).unwrap();
    let source = io::repeat(0).take(LEN - 3).chain(&b"end"[..]);
    let file = PackageWriter::new(file)
        .add_file("a.bin", LEN, source)
        .unwrap()
        .add_file("b.bin", 4, &b"next"[..])
        .unwrap()
        .finish()
        .unwrap();
    drop(file);
    let mut pkg = PackageArchive::open(fs::File::open(&path).unwrap(), Limits::default()).unwrap();
    for name in ["a.bin", "b.bin"] {
        assert_eq!(
            pkg.stored_range_unverified_full(name).unwrap().start % 4096,
            0
        );
    }
    let mut end = [0; 3];
    pkg.read_range_unverified("a.bin", LEN - 3, &mut end)
        .unwrap();
    assert_eq!(&end, b"end");
    assert_eq!(pkg.copy("a.bin", LEN, io::sink()).unwrap(), LEN);
    assert!(pkg.stored_range_unverified("b.bin", 0..4).unwrap().start > LEN);
    assert_eq!(pkg.read("b.bin", 4).unwrap(), b"next");
    drop(pkg);
    let status = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            r#"
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    assert z.getinfo('a.bin').file_size == 2**32 + 33
    assert z.getinfo('b.bin').header_offset > 2**32
    assert z.read('b.bin') == b'next'
    assert z.testzip() is None
"#,
        )
        .arg(&path)
        .status();
    fs::remove_file(path).unwrap();
    assert!(status.unwrap().success());
}

#[cfg(unix)]
#[test]
fn confines_root_manifest_before_parsing() {
    let root = scratch("manifest-symlink");
    let package = root.join("package");
    fs::create_dir(&package).unwrap();
    write(&root.join("outside.json"), "this should never be parsed");
    std::os::unix::fs::symlink("../outside.json", package.join("manifest.json")).unwrap();
    let error = ModelPackage::open(package).unwrap_err();
    assert!(
        error.to_string().contains("outside package root"),
        "{error}"
    );
}

#[test]
fn portable_fallback_requires_explicit_opt_in_and_preserves_constraints() {
    use onnx_model_package::{ComponentReference, Manifest};
    let mut index: Manifest = serde_json::from_slice(
        &std::fs::read(fixture("valid-package").join("manifest.json")).unwrap(),
    )
    .unwrap();
    let ComponentReference::Inline(component) = index.components.get_mut("model").unwrap() else {
        panic!("fixture inline component")
    };
    let other = SelectionRequest::for_execution_provider("OtherExecutionProvider");
    let cuda = SelectionRequest::for_execution_provider("CUDAExecutionProvider");
    let candidate = component.variants.get_mut("cpu-fp16").unwrap();
    candidate.ep = None;
    candidate.device = None;
    candidate.compatibility_string = None;
    assert!(component.select_variant(&other).is_err());
    component
        .variants
        .get_mut("cpu-fp16")
        .unwrap()
        .additional_metadata
        .insert("provider_independent".into(), true.into());
    assert_eq!(component.select_variant(&other).unwrap().0, "cpu-fp16");
    assert_ne!(component.select_variant(&cuda).unwrap().0, "cpu-fp16");
    assert!(
        component
            .select_variant(&SelectionRequest {
                precision: Some("unsupported".into()),
                ..other.clone()
            })
            .is_err()
    );
    component.variants.get_mut("cpu-fp16").unwrap().device = Some("pinned".into());
    assert!(component.select_variant(&other).is_err());
}
