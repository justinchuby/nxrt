use std::path::{Path, PathBuf};

/// Validate inference metadata, as a package or as a bare document.
///
/// Two modes, because they answer different questions:
///
/// * **package** (default) checks the document and the presence of its declared
///   files. Graph signatures and runtime capabilities require preparation.
/// * **`--metadata-only`** — the document alone is valid. This is what a
///   *publisher* needs: a package on a model hub can be hundreds of gigabytes,
///   and requiring its weights to be present before its metadata could be
///   checked would mean nobody checks metadata before uploading it.
///
/// Both modes refuse the retired `model.io` block with the same error, so a
/// package that would fail to load fails here first.
fn main() {
    let mut metadata_only = false;
    let mut show_shape = false;
    let mut paths: Vec<PathBuf> = Vec::new();
    for argument in std::env::args_os().skip(1) {
        match argument.to_string_lossy().as_ref() {
            "--metadata-only" => metadata_only = true,
            "--shape" => show_shape = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return;
            }
            _ => paths.push(PathBuf::from(&argument)),
        }
    }
    if paths.is_empty() {
        eprintln!("{USAGE}");
        std::process::exit(2);
    }

    let mut failed = false;
    for input in paths {
        match validate(&input, metadata_only) {
            Ok(shape) => {
                if show_shape {
                    println!("valid: {} [{}]", input.display(), shape);
                } else {
                    println!("valid: {}", input.display());
                }
            }
            Err(error) => {
                failed = true;
                eprintln!("invalid: {}: {error}", input.display());
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
}

const USAGE: &str = "\
validate_metadata — check inference metadata

    validate_metadata <metadata-file-or-package-dir> [...]
        Full package validation: the document is valid and every artifact it
        names is present.

    validate_metadata --metadata-only <metadata-file-or-package-dir> [...]
        Document validation only. Use this to check a package's metadata
        without its weights -- for example before uploading to a model hub.

    validate_metadata --shape [...]
        Report v3 program and graph counts or classify a pipeline as a single decoder (with or
        without the decode contract), or a composite pipeline and how many graph
        components it names. This is the triage question when migrating a fleet.
";

fn validate(input: &Path, metadata_only: bool) -> Result<String, String> {
    use nxrt_metadata::program::{self, Component};
    let path = if input.is_dir() {
        nxrt_metadata::find_metadata_path(input).ok_or_else(|| {
            format!(
                "no inference_metadata.yaml, .yml or .json in {}; declare package metadata",
                input.display()
            )
        })?
    } else {
        input.to_path_buf()
    };
    let source = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
    if let Some(checked) =
        program::discover(&source, Default::default()).map_err(|e| e.to_string())?
    {
        let root = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut graphs = 0;
        for (key, component) in &checked.document().components {
            if let Component::Graph { graph, .. } = component {
                graphs += 1;
                if !metadata_only {
                    nxrt_metadata::resolve_package_artifact(root, graph, key)
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        if !metadata_only {
            for (asset, field) in checked.assets() {
                nxrt_metadata::resolve_package_artifact(root, asset, field)
                    .map_err(|e| e.to_string())?;
            }
        }
        return Ok(format!(
            "v3 programs={}, graphs={graphs}, assets={}",
            checked.document().programs.len(),
            checked.assets().len()
        ));
    }
    let metadata = if metadata_only {
        let metadata =
            nxrt_metadata::parse_metadata(&source, path.extension().and_then(|s| s.to_str()))
                .map_err(|error| error.to_string())?;
        nxrt_metadata::validate_metadata(&metadata).map_err(|errors| errors.join("; "))?;
        metadata
    } else {
        nxrt_metadata::load_metadata_package(&path).map_err(|error| error.to_string())?
    };
    Ok(shape_of(&metadata))
}

/// How this package will be executed, which is the migration triage question.
///
/// Both layers of the shared classification are reported, because they answer
/// different halves of "will this load and how". A package can be a
/// structurally recognizable single decoder and still not name the decode step,
/// which is what a fleet migration needs to see rather than have folded into a
/// yes/no.
fn shape_of(metadata: &nxrt_metadata::InferenceMetadata) -> String {
    use nxrt_metadata::GraphCardinality::{Composite, NoGraph, SingleGraph};

    let Some(pipeline) = metadata.pipeline.as_ref() else {
        return "no workflow".to_string();
    };
    let classification = nxrt_metadata::classify_workflow(&pipeline.workflow);
    // "graph component", not "ONNX component": an `adapter` is an artifact the
    // package ships and something has to execute, and it counts here exactly as
    // the classification counts it. Saying "ONNX" would report three for a
    // package with one graph and two adapters, and the republishing step tells
    // a publisher to check this number against the one they expect.
    match classification.cardinality() {
        NoGraph => "workflow with no graph component".to_string(),
        SingleGraph if classification.contracted_single_decoder().is_some() => {
            "single-decoder workflow".to_string()
        }
        SingleGraph if classification.is_single_decoder() => {
            "single-decoder workflow, no decode contract".to_string()
        }
        SingleGraph if classification.decoder_evidence().contradictory() => {
            "one graph component declaring the decode contract but no port roles".to_string()
        }
        SingleGraph => "one graph component, not a decoder".to_string(),
        Composite => format!(
            "composite workflow ({} graph components)",
            classification.graph_component_count()
        ),
    }
}
