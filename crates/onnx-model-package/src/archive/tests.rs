use super::*;
use std::{cell::RefCell, io::Cursor, rc::Rc};
use zip::{ZipWriter, write::SimpleFileOptions};

const MANIFEST: &[u8] = include_bytes!("../../tests/fixtures/valid-package/manifest.json");
const WEIGHT: &str = "weights.bin";

struct Counted {
    source: Cursor<Vec<u8>>,
    reads: Rc<RefCell<Vec<Range<u64>>>>,
}
impl Read for Counted {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let at = self.source.position();
        let n = self.source.read(out)?;
        self.reads.borrow_mut().push(at..at + n as u64);
        Ok(n)
    }
}
impl Seek for Counted {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.source.seek(pos)
    }
}

fn open(bytes: Vec<u8>) -> Result<PackageArchive<Cursor<Vec<u8>>>> {
    PackageArchive::open(Cursor::new(bytes), Limits::default())
}

fn archive() -> Vec<u8> {
    PackageWriter::new(Cursor::new(Vec::new()))
        .add_file("manifest.json", MANIFEST.len() as u64, MANIFEST)
        .unwrap()
        .add_file(WEIGHT, 4, &b"data"[..])
        .unwrap()
        .finish()
        .unwrap()
        .into_inner()
}

#[test]
fn bounded_store_reads_skip_unselected_weights() {
    const SIZE: usize = 8 << 20;
    const AT: usize = 4_000_001;
    let mut weight = vec![0; SIZE];
    for (i, b) in weight[AT..AT + 64].iter_mut().enumerate() {
        *b = i as u8;
    }
    let mut builder = ZipWriter::new(Cursor::new(Vec::new()));
    let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    builder.start_file("unused.bin", stored).unwrap();
    builder.write_all(&vec![1; SIZE]).unwrap();
    builder.start_file(WEIGHT, stored.large_file(true)).unwrap();
    builder.write_all(&weight).unwrap();
    builder
        .start_file(
            "manifest.json",
            stored.compression_method(CompressionMethod::Deflated),
        )
        .unwrap();
    builder.write_all(MANIFEST).unwrap();
    let bytes = builder.finish().unwrap().into_inner();
    let len = bytes.len() as u64;
    let reads = Rc::new(RefCell::new(Vec::new()));
    let reader = Counted {
        source: Cursor::new(bytes),
        reads: reads.clone(),
    };
    let mut pkg = PackageArchive::open(reader, Limits::default()).unwrap();
    let unused = pkg
        .stored_range_unverified("unused.bin", 0..SIZE as u64)
        .unwrap();
    let stored = pkg.stored_range_unverified(WEIGHT, 0..SIZE as u64).unwrap();
    let index = pkg.zip.central_directory_start();
    let mut tail = 0;
    let mut directory = 0;
    let mut local = 0;
    for r in reads.take() {
        assert!(
            r.end <= unused.start || r.start >= unused.end,
            "touched unused payload {r:?}"
        );
        let n = r.end - r.start;
        if r.end > len - 22 {
            tail += n
        } else if r.start >= index {
            directory += n
        } else {
            local += n
        }
    }
    eprintln!(
        "open: tail scans {tail}, directory {directory}, local {local}, total {} bytes",
        tail + directory + local
    );
    assert!(tail + directory + local < 128 << 10);
    let mut output = [0; 64];
    pkg.read_range_unverified(WEIGHT, AT as u64, &mut output)
        .unwrap();
    assert_eq!(output, weight[AT..AT + 64]);
    let offset = stored.start + AT as u64;
    assert_eq!(reads.take(), vec![offset..offset + 64]);
    assert!(
        pkg.read_range_unverified(WEIGHT, SIZE as u64 - 63, &mut output)
            .is_err()
    );
    assert!(
        pkg.read_range_unverified(WEIGHT, u64::MAX, &mut output)
            .is_err()
    );
    assert!(
        pkg.read_range_unverified("manifest.json", 0, &mut output)
            .is_err()
    );
    assert!(pkg.read("manifest.json", 1).is_err());
    assert!(reads.take().is_empty());
    assert_eq!(
        pkg.read("manifest.json", crate::MAX_JSON_BYTES).unwrap(),
        MANIFEST
    );
    assert!(reads.take().iter().all(|r| r.start >= stored.end));
}

#[test]
fn copy_never_forwards_extra_decoded_bytes_to_the_sink() {
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    zip.start_file(
        "plan",
        SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
    )
    .unwrap();
    zip.write_all(&[7; 256]).unwrap();
    let mut bytes = zip.finish().unwrap().into_inner();
    let mut source = open(bytes.clone()).unwrap();
    let mut sink = Vec::new();
    assert!(source.copy("plan", 255, &mut sink).is_err());
    assert!(sink.is_empty());
    assert_eq!(source.copy("plan", 256, &mut sink).unwrap(), 256);
    assert_eq!(sink, [7; 256]);
    // Both headers declare fewer bytes than the compressed stream emits.
    let cd = source.zip.central_directory_start() as usize;
    for start in [22, cd + 24] {
        bytes[start..start + 4].copy_from_slice(&255u32.to_le_bytes());
    }
    sink.clear();
    let error = open(bytes)
        .unwrap()
        .copy("plan", 255, &mut sink)
        .unwrap_err();
    assert!(error.to_string().contains("plan"), "{error}");
    assert!(sink.len() <= 255);
}

#[test]
fn deterministic_aligned_writer_and_selected_verification() {
    let mut bytes = archive();
    assert_eq!(bytes, archive());
    // Local header padding uses Data Stream Alignment. 0xcafe denotes a JAR.
    let extra = 30 + "manifest.json".len();
    assert_eq!(&bytes[extra..extra + 2], &0xa11eu16.to_le_bytes());
    let mut pkg = open(bytes.clone()).unwrap();
    pkg.verify_all().unwrap();
    for (name, size) in pkg.members() {
        let range = pkg.stored_range_unverified_full(name).unwrap();
        assert_eq!(range.start % 4096, 0, "{name}");
        assert_eq!(range.end - range.start, size);
    }
    let data = pkg.stored_range_unverified(WEIGHT, 0..4).unwrap();
    assert_eq!(data.start % 4096, 0);
    bytes[data.start as usize] ^= 1;
    let mut corrupt = open(bytes).unwrap();
    corrupt.verify("manifest.json").unwrap();
    assert!(
        corrupt
            .verify_all()
            .unwrap_err()
            .to_string()
            .contains(WEIGHT)
    );
    assert!(corrupt.read(WEIGHT, 4).is_err());
}

#[test]
fn reject_nonportable_names_collisions_and_wrong_source_lengths() {
    for name in [
        "a/cOn.txt",
        "AUX",
        "c/LpT1",
        "../a",
        "/a",
        "C:/a",
        "a\\b",
        "a/./b",
        "a//b",
        "a.",
        "a/",
        "a\0b",
        "a:b",
    ] {
        assert!(
            PackageWriter::new(Cursor::new(Vec::new()))
                .add_file(name, 0, io::empty())
                .is_err(),
            "{name}"
        );
    }
    for pair in [
        ["a", "a"],
        ["a", "a/b"],
        ["A/b", "a"],
        ["A", "a"],
        ["b", "a"],
    ] {
        assert!(
            PackageWriter::new(Cursor::new(Vec::new()))
                .add_file(pair[0], 0, io::empty())
                .unwrap()
                .add_file(pair[1], 0, io::empty())
                .is_err()
        );
    }
    for length in [1, 3] {
        assert!(
            PackageWriter::new(Cursor::new(Vec::new()))
                .add_file("a", length, &b"hi"[..])
                .is_err()
        );
    }
}

#[test]
fn reject_invalid_headers_and_excessive_index_before_reading_content() {
    let bytes = archive();
    let cd = open(bytes.clone()).unwrap().zip.central_directory_start() as usize;
    for offset in [
        0,
        6,
        8,
        14,
        18,
        22,
        30,
        cd,
        cd + 8,
        cd + 34,
        cd + 42,
        bytes.len() - 18,
        bytes.len() - 10,
    ] {
        let mut bad = bytes.clone();
        bad[offset] ^= 1;
        assert!(open(bad).is_err(), "changed byte {offset}");
    }
    assert!(open(bytes[..bytes.len() - 1].to_owned()).is_err());
    for limits in [
        Limits {
            entries: 1,
            ..Limits::default()
        },
        Limits {
            index_bytes: 1,
            ..Limits::default()
        },
        Limits {
            local_header_bytes: 1,
            ..Limits::default()
        },
    ] {
        assert!(PackageArchive::open(Cursor::new(&bytes), limits).is_err());
    }
    let mut commented = bytes;
    commented.truncate(commented.len() - 2);
    commented.extend(u16::MAX.to_le_bytes());
    commented.extend(vec![b'x'; 65535]);
    open(commented).unwrap().verify_all().unwrap();
}

#[test]
fn zip64_entry_count_and_corrupt_locator() {
    let mut builder = ZipWriter::new(Cursor::new(Vec::new()));
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    for i in 0..65536 {
        builder.start_file(format!("f{i}"), options).unwrap();
    }
    let mut bytes = builder.finish().unwrap().into_inner();
    let pkg = PackageArchive::open(Cursor::new(&bytes), Limits::default()).unwrap();
    assert_eq!(pkg.members().count(), 65536);
    drop(pkg);
    let locator = bytes.len() - 22 - 20;
    assert_eq!(&bytes[locator..locator + 4], b"PK\x06\x07");
    bytes[locator + 8..locator + 16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(open(bytes).is_err());
}

#[test]
fn reject_conflicting_entries_links_descriptors_and_expansion() {
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    writer.start_file("foo", options).unwrap();
    writer.start_file("bar", options).unwrap();
    let bytes = writer.finish().unwrap().into_inner();
    let cd = open(bytes.clone()).unwrap().zip.central_directory_start() as usize;
    for name in [b"foo", b"FOO", b"../"] {
        let mut bad = bytes.clone();
        for at in [33 + 30, cd + 49 + 46] {
            bad[at..at + 3].copy_from_slice(name);
        }
        assert!(open(bad).is_err());
    }
    let mut overlap = bytes.clone();
    for at in [18, 22, cd + 20, cd + 24] {
        overlap[at] = 1;
    }
    assert!(
        open(overlap)
            .err()
            .unwrap()
            .to_string()
            .contains("overlapping")
    );
    let mut descriptor = bytes;
    descriptor[6] |= 8;
    descriptor[cd + 8] |= 8;
    assert!(open(descriptor).is_err());

    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    writer.add_symlink("link", "other", options).unwrap();
    assert!(open(writer.finish().unwrap().into_inner()).is_err());

    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    for name in ["a", "b"] {
        writer
            .start_file(
                name,
                options.compression_method(CompressionMethod::Deflated),
            )
            .unwrap();
        writer.write_all(&[0; 128]).unwrap();
    }
    let source = writer.finish().unwrap();
    let limits = Limits {
        inflated_bytes: 255,
        ..Limits::default()
    };
    assert!(PackageArchive::open(source, limits).is_err());
}

#[test]
fn graph_selection_reads_only_selected_descriptors_and_excludes_host_paths() {
    let digest = "a".repeat(64);
    let manifest = serde_json::json!({
        "schema_version":"1.0", "layout":"installed",
        "components":{"image":"descriptors","other":"absent"},
        "shared_assets":{(digest.clone()):"assets"}
    })
    .to_string();
    let component = serde_json::json!({
        "component_name":"image",
        "variants":{
            "cpu":{"variant_directory":"v","executor_info":{"ort":"executor.json"}},
            "escape":{"variant_directory":"v","executor_info":{"nxrt":{"model_file":"../assets/model.onnx"}}},
            "wrong":{"variant_directory":".","executor_info":{"nxrt":{"schema_version":"2.0","model_file":"assets/model.onnx"}}}
        }
    }).to_string();
    let executor = serde_json::json!({
        "model_file":format!("sha256:{digest}/model.onnx"),
        "tokenizer":"not-installed","inference_metadata":"not-installed"
    })
    .to_string();
    let mut writer = PackageWriter::new(Cursor::new(Vec::new()));
    for (name, data) in [
        ("assets/model.onnx", "graph"),
        ("descriptors/component.json", component.as_str()),
        ("manifest.json", manifest.as_str()),
        ("v/executor.json", executor.as_str()),
    ] {
        writer = writer
            .add_file(name, data.len() as u64, data.as_bytes())
            .unwrap();
    }
    let mut archive = open(writer.finish().unwrap().into_inner()).unwrap();
    let mut select = |name: &str, limit| {
        archive
            .select_graph_index(Some("image"), &crate::SelectionRequest::named(name), limit)
            .map(|i| i.model_member().to_owned())
    };
    assert_eq!(select("cpu", 4096).unwrap(), "assets/model.onnx");
    assert!(
        select("cpu", manifest.len() as u64)
            .unwrap_err()
            .to_string()
            .contains("component.json")
    );
    assert!(
        select("escape", 4096)
            .unwrap_err()
            .to_string()
            .contains("escapes")
    );
    assert!(
        select("wrong", 4096)
            .unwrap_err()
            .to_string()
            .contains("executor schema")
    );
}

fn prepared_target() -> crate::PreparedTarget {
    crate::PreparedTarget {
        graph: "g1".into(),
        weights: "w1".into(),
        profile: crate::PreparedProfile {
            semantics: "s1".into(),
            provider_abi: "p1".into(),
            compiler_abi: "c1".into(),
            runtime_abi: "r1".into(),
            device: "d1".into(),
            precision: "fp32".into(),
            shape: "row".into(),
            capacity: "8".into(),
            options: "opt1".into(),
        },
    }
}

#[test]
fn prepared_selection_checks_only_the_exact_member_before_approval() {
    use crate::{PreparedSelection, PreparedTarget, SelectionRequest};
    let target = prepared_target();
    let other = PreparedTarget {
        profile: crate::PreparedProfile {
            capacity: "16".into(),
            ..target.profile.clone()
        },
        ..target.clone()
    };
    let digest = "e".repeat(64);
    let doc = serde_json::json!({
        "schema_version":"1.0","shared_assets":{(digest.clone()):"assets"},
        "components":{"model":{"component_name":"model","variants":{
            "live":{"variant_directory":"v","executor_info":{"nxrt":{
                "model_file":"source.onnx","prepared_v1":[
                    {"target":target,"file":format!("sha256:{digest}/plan")},
                    {"target":other,"file":"../escape"}
                ]}}}
        }}}
    })
    .to_string();
    let mut writer = PackageWriter::new(Cursor::new(Vec::new()));
    for (name, bytes) in [
        ("assets/plan", "plan"),
        ("manifest.json", &doc),
        ("v/source.onnx", "graph"),
    ] {
        writer = writer
            .add_file(name, bytes.len() as u64, bytes.as_bytes())
            .unwrap();
    }
    let mut bytes = writer.finish().unwrap().into_inner();
    let mut archive = open(bytes.clone()).unwrap();
    let index = archive
        .select_graph_index(None, &SelectionRequest::default(), 4096)
        .unwrap();
    let sibling = archive
        .select_graph_index(
            Some("model"),
            &SelectionRequest::named("live"),
            doc.len() as u64,
        )
        .unwrap();
    assert_eq!(archive.manifest.strong_count(), 2);
    assert!(
        archive
            .select_graph_index(None, &SelectionRequest::default(), doc.len() as u64 - 1)
            .err()
            .unwrap()
            .to_string()
            .contains("read limit")
    );
    drop(sibling);
    let miss = PreparedTarget {
        profile: crate::PreparedProfile {
            device: "d2".into(),
            ..target.profile.clone()
        },
        ..target.clone()
    };
    let skip = |t| {
        index.load_prepared(
            t,
            4,
            |_, _| panic!("unexpected read"),
            |_, _| panic!("unexpected approval"),
        )
    };
    assert_eq!(skip(&miss).unwrap(), PreparedSelection::Incompatible);
    assert!(skip(&other).unwrap_err().to_string().contains("escapes"));
    let load = |a: &mut PackageArchive<Cursor<Vec<u8>>>,
                limit,
                approve: fn(&PreparedTarget, &[u8]) -> bool| {
        index.load_prepared(&target, limit, |name, bound| a.read(name, bound), approve)
    };
    assert!(
        load(&mut archive, 3, |_, _| panic!("oversize"))
            .unwrap_err()
            .to_string()
            .contains("read limit")
    );
    assert!(
        load(&mut archive, 4, |_, _| false)
            .unwrap_err()
            .to_string()
            .contains("host rejected")
    );
    assert_eq!(
        load(&mut archive, 4, |_, b| b == b"plan").unwrap(),
        PreparedSelection::Admitted(b"plan".to_vec())
    );
    let span = archive.stored_range_unverified_full("assets/plan").unwrap();
    bytes[span.start as usize] ^= 1;
    let mut corrupt = open(bytes).unwrap();
    let error = load(&mut corrupt, 4, |_, _| panic!("corrupt payload")).unwrap_err();
    assert!(error.to_string().contains("assets/plan"), "{error}");
    drop(index);
    assert!(archive.manifest.upgrade().is_none());
}

const SHARED_EXECUTOR: &str = r#"{"model_file":"source.onnx","opaque_provider_option":[42,true]}"#;

fn shared_source(weights: &str, executor: &str) -> Vec<u8> {
    let mut w = PackageWriter::new(Cursor::new(Vec::new()));
    let variant =
        serde_json::json!({"variant_directory":"v", "executor_info":{"nxrt":"exec.json"}});
    let component =
        serde_json::json!({"component_name":"model","variants":{"warm":variant, "other":variant}})
            .to_string();
    for (name, bytes) in [
        ("components/component.json", component.as_str()),
        (
            "manifest.json",
            r#"{"schema_version":"1.0","components":{"model":"components"},"extension":{"keep":7}}"#,
        ),
        ("v/exec.json", executor),
        ("v/source.onnx", "graph"),
        (WEIGHT, weights),
    ] {
        w = w
            .add_file(name, bytes.len() as u64, bytes.as_bytes())
            .unwrap();
    }
    w.finish().unwrap().into_inner()
}

#[test]
fn repack_preserves_shared_executor_and_verifies_all_source_members() {
    use crate::{PreparedArtifact, PreparedSelection, SelectionRequest};
    let mut bytes = shared_source("data", SHARED_EXECUTOR);
    let mut original = open(bytes.clone()).unwrap();
    let artifact = PreparedArtifact {
        target: prepared_target(),
        file: "a/plan.bin".into(),
    };
    fn export(artifact: &PreparedArtifact) -> crate::PreparedExport<'_, &[u8]> {
        crate::PreparedExport {
            component: "model",
            variant: "warm",
            artifact,
            length: 4,
            source: b"plan",
        }
    }
    let repack = |archive: &mut PackageArchive<Cursor<Vec<u8>>>, artifact: &PreparedArtifact| {
        archive
            .repack_with_prepared(Cursor::new(Vec::new()), [export(artifact)])
            .map(Cursor::into_inner)
    };
    for file in [
        "../escape",
        "EXEC.json",
        "source.onnx",
        "source.onnx/nested",
        "sha256:bad",
    ] {
        let invalid = PreparedArtifact {
            file: file.into(),
            ..artifact.clone()
        };
        assert!(repack(&mut original, &invalid).is_err(), "{file}");
    }
    let not_empty = original
        .repack_with_prepared(Cursor::new(vec![1]), [export(&artifact)])
        .unwrap_err();
    assert!(not_empty.to_string().contains("empty destination"));
    let result = repack(&mut original, &artifact).unwrap();
    assert_eq!(result, repack(&mut original, &artifact).unwrap());
    let mut updated = open(result).unwrap();
    updated.verify_all().unwrap();
    assert!(
        repack(&mut updated, &artifact)
            .unwrap_err()
            .to_string()
            .contains("already has")
    );
    let select = |archive: &mut PackageArchive<Cursor<Vec<u8>>>, variant| {
        let index = archive
            .select_graph_index(None, &SelectionRequest::named(variant), 4096)
            .unwrap();
        index
            .load_prepared(
                &artifact.target,
                4,
                |name, limit| archive.read(name, limit),
                |_, b| b == b"plan",
            )
            .unwrap()
    };
    assert_eq!(select(&mut original, "warm"), PreparedSelection::Absent);
    assert_eq!(select(&mut updated, "other"), PreparedSelection::Absent);
    assert_eq!(
        select(&mut updated, "warm"),
        PreparedSelection::Admitted(b"plan".to_vec())
    );
    assert_eq!(
        updated.read("v/exec.json", 4096).unwrap(),
        SHARED_EXECUTOR.as_bytes()
    );
    let doc: serde_json::Value =
        serde_json::from_slice(&updated.read("manifest.json", 4096).unwrap()).unwrap();
    assert_eq!(doc["extension"]["keep"], 7);
    assert_eq!(
        doc["components"]["model"]["variants"]["warm"]["executor_info"]["nxrt"]["opaque_provider_option"]
            [0],
        42
    );
    // Adding another profile to the now-inline executor retains the first.
    let mut second = artifact.clone();
    second.file = "z/second.bin".into();
    second.target.profile.shape = "wide".into();
    let mut both = open(repack(&mut updated, &second).unwrap()).unwrap();
    assert_eq!(
        select(&mut both, "warm"),
        PreparedSelection::Admitted(b"plan".to_vec())
    );
    let index = both
        .select_graph_index(None, &SelectionRequest::named("warm"), 4096)
        .unwrap();
    assert_eq!(
        index
            .load_prepared(
                &second.target,
                4,
                |name, limit| {
                    assert_eq!(name, "v/z/second.bin");
                    both.read(name, limit)
                },
                |_, b| b == b"plan"
            )
            .unwrap(),
        PreparedSelection::Admitted(b"plan".to_vec())
    );
    let span = original
        .stored_range_unverified_full("weights.bin")
        .unwrap();
    bytes[span.start as usize] ^= 1;
    let err = repack(&mut open(bytes).unwrap(), &artifact).unwrap_err();
    assert!(err.to_string().contains("weights.bin"), "{err}");
}

#[test]
fn repack_streams_shared_weights_once_for_all_variants_and_targets() {
    use crate::{PreparedArtifact, PreparedExport, PreparedSelection, SelectionRequest};
    let reads = Rc::new(RefCell::new(Vec::new()));
    let reader = Counted {
        source: Cursor::new(shared_source(&"x".repeat(1 << 20), SHARED_EXECUTOR)),
        reads: reads.clone(),
    };
    let mut archive = PackageArchive::open(reader, Limits::default()).unwrap();
    let weights = archive.stored_range_unverified_full(WEIGHT).unwrap();
    let profiles = [
        ("warm", "small", "8", "one"),
        ("other", "alt", "8", "two"),
        ("warm", "large", "16", "three"),
    ]
    .map(|(variant, file, capacity, bytes)| {
        let mut target = prepared_target();
        target.profile.capacity = capacity.into();
        (
            variant,
            PreparedArtifact {
                target,
                file: file.into(),
            },
            bytes.as_bytes(),
        )
    });
    let exports = || {
        profiles
            .iter()
            .map(|(variant, artifact, bytes)| PreparedExport {
                component: "model",
                variant,
                artifact,
                length: bytes.len() as u64,
                source: *bytes,
            })
    };
    reads.take();
    let result = archive
        .repack_with_prepared(Cursor::new(Vec::new()), exports())
        .unwrap()
        .into_inner();
    let copied: u64 = reads
        .take()
        .iter()
        .map(|r| {
            r.end
                .min(weights.end)
                .saturating_sub(r.start.max(weights.start))
        })
        .sum();
    assert_eq!(copied, weights.end - weights.start);
    assert_eq!(
        archive
            .repack_with_prepared(Cursor::new(Vec::new()), exports().rev())
            .unwrap()
            .into_inner(),
        result
    );
    // Individually valid shared documents must not expand without bound.
    let huge = SHARED_EXECUTOR.to_owned() + &" ".repeat(crate::MAX_JSON_BYTES as usize / 2);
    let mut oversized = open(shared_source("data", &huge)).unwrap();
    let mut sink = Cursor::new(Vec::new());
    let error = oversized
        .repack_with_prepared(&mut sink, exports())
        .unwrap_err();
    assert!(error.to_string().contains("shared JSON budget"), "{error}");
    assert!(sink.get_ref().is_empty());

    let mut updated = open(result).unwrap();
    updated.verify_all().unwrap();
    for (variant, artifact, bytes) in profiles {
        let index = updated
            .select_graph_index(None, &SelectionRequest::named(variant), 4096)
            .unwrap();
        let selected = index
            .load_prepared(
                &artifact.target,
                16,
                |name, limit| updated.read(name, limit),
                |_, data| data == bytes,
            )
            .unwrap();
        assert_eq!(selected, PreparedSelection::Admitted(bytes.to_vec()));
    }
}

#[test]
fn repack_preflights_the_whole_batch_and_checks_stream_lengths() {
    use crate::{PreparedArtifact, PreparedExport};
    struct Unread;
    impl Read for Unread {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            panic!("opened a payload before validating all destinations")
        }
    }
    let mut archive = open(shared_source("data", SHARED_EXECUTOR)).unwrap();
    let first = PreparedArtifact {
        target: prepared_target(),
        file: "plan".into(),
    };
    let mut sink = Cursor::new(Vec::new());
    assert!(
        archive
            .repack_with_prepared::<_, Unread>(&mut sink, [])
            .is_err()
    );
    for (variant, file, length, message) in [
        ("warm", "second", 1, "already has"),
        ("other", "plan", 1, "colliding"),
        ("other", "PLAN", 1, "colliding"),
        ("other", "plan/nested", 1, "colliding"),
        ("other", "second", 0, "nonempty"),
    ] {
        let second = PreparedArtifact {
            target: prepared_target(),
            file: file.into(),
        };
        let exports = [
            PreparedExport {
                component: "model",
                variant: "warm",
                artifact: &first,
                length: 1,
                source: Unread,
            },
            PreparedExport {
                component: "model",
                variant,
                artifact: &second,
                length,
                source: Unread,
            },
        ];
        let error = archive
            .repack_with_prepared(&mut sink, exports)
            .unwrap_err();
        assert!(error.to_string().contains(message), "{error}");
        assert!(sink.get_ref().is_empty());
    }
    for length in [3, 5] {
        let export = PreparedExport {
            component: "model",
            variant: "warm",
            artifact: &first,
            length,
            source: &b"plan"[..],
        };
        let error = archive
            .repack_with_prepared(Cursor::new(Vec::new()), [export])
            .unwrap_err();
        assert!(
            error.to_string().contains("v/plan") && error.to_string().contains("source length"),
            "{error}"
        );
    }
}

#[test]
fn repack_shares_one_verified_member_across_exact_profiles() {
    use crate::{PreparedArtifact, PreparedExport, PreparedSelection, SelectionRequest};

    // Exceed two comparison buffers, including a partial final read.
    const SIZE: usize = 16385;
    fn profile(device: &str) -> PreparedArtifact {
        let mut target = prepared_target();
        target.profile.device = device.into();
        PreparedArtifact {
            target,
            file: "prepared/shared".into(),
        }
    }
    fn export<'a>(
        artifact: &'a PreparedArtifact,
        source: &'a [u8],
    ) -> PreparedExport<'a, &'a [u8]> {
        PreparedExport {
            component: "model",
            variant: "warm",
            artifact,
            length: SIZE as u64,
            source,
        }
    }
    let bytes = vec![7; SIZE];
    let (a, b) = (profile("a"), profile("b"));
    let mut source = open(shared_source("xyz", SHARED_EXECUTOR)).unwrap();
    let sink = || Cursor::new(Vec::new());
    let pair = source
        .repack_with_prepared(sink(), [export(&b, &bytes), export(&a, &bytes)])
        .unwrap();
    let single = source
        .repack_with_prepared(sink(), [export(&a, &bytes)])
        .unwrap();
    let mut previous = open(single.into_inner()).unwrap();
    let incremental = previous
        .repack_with_prepared(sink(), [export(&b, &bytes)])
        .unwrap();
    assert_eq!(pair.get_ref(), incremental.get_ref());
    let mut package = open(pair.into_inner()).unwrap();
    assert_eq!(
        package
            .members()
            .filter(|(name, _)| name.starts_with("v/prepared/"))
            .collect::<Vec<_>>(),
        [("v/prepared/shared", SIZE as u64)]
    );
    let index = package
        .select_graph_index(None, &SelectionRequest::named("warm"), 4096)
        .unwrap();
    for artifact in [&a, &b] {
        let result = index
            .load_prepared(
                &artifact.target,
                SIZE as u64,
                |name, limit| package.read(name, limit),
                |target, payload| target == &artifact.target && payload == bytes,
            )
            .unwrap();
        assert!(matches!(result, PreparedSelection::Admitted(_)));
    }

    let mut changed = bytes.clone();
    changed[SIZE - 1] ^= 1;
    let long = vec![7; SIZE + 1];
    for mismatch in [&changed[..], &bytes[..SIZE - 1], &long[..]] {
        for error in [
            source
                .repack_with_prepared(sink(), [export(&a, &bytes), export(&b, mismatch)])
                .unwrap_err(),
            previous
                .repack_with_prepared(sink(), [export(&b, mismatch)])
                .unwrap_err(),
        ] {
            let message = error.to_string();
            assert!(
                message.contains("v/prepared/shared")
                    && message.contains("different prepared payloads"),
                "{message}"
            );
        }
    }
    let mut invalid = export(&b, &bytes);
    invalid.length -= 1;
    let mut destination = sink();
    let error = source
        .repack_with_prepared(&mut destination, [export(&a, &bytes), invalid])
        .unwrap_err();
    assert!(error.to_string().contains("lengths"), "{error}");
    assert!(destination.get_ref().is_empty());
    let mut invalid = export(&b, &bytes);
    invalid.variant = "other";
    let error = previous
        .repack_with_prepared(&mut destination, [invalid])
        .unwrap_err();
    assert!(error.to_string().contains("colliding"), "{error}");
    assert!(destination.get_ref().is_empty());
}

#[test]
fn directory_preview_uses_only_a_bounded_tail() {
    let data = vec![5u8; 512 * 1024];
    let bytes = PackageWriter::new(Cursor::new(Vec::new()))
        .add_file("manifest.json", MANIFEST.len() as u64, MANIFEST)
        .unwrap()
        .add_file(WEIGHT, data.len() as u64, data.as_slice())
        .unwrap()
        .finish()
        .unwrap()
        .into_inner();
    let total = bytes.len() as u64;
    let tail = &bytes[bytes.len() - 262144..];
    let limits = Limits::default();
    let preview = DirectoryPreview::from_tail(tail, total, limits).unwrap();
    assert!(preview.has_manifest && preview.contains(WEIGHT));
    assert_eq!(preview.entries, 2);
    assert_eq!(preview.declared_bytes, (MANIFEST.len() + data.len()) as u64);
    assert!(DirectoryPreview::from_tail(&bytes[bytes.len() - 22..], total, limits).is_err());
    assert!(DirectoryPreview::from_tail(tail, total + 1, limits).is_err());
    assert!(DirectoryPreview::from_tail(tail, 10, limits).is_err());
    assert!(
        DirectoryPreview::from_tail(
            tail,
            total,
            Limits {
                entries: 1,
                ..limits
            }
        )
        .is_err()
    );
}

// A ZIP64 footer can be far beyond a 32-bit file position even when
// the entire central directory fits in the preview window.
#[test]
fn preview_zip64_offsets_without_materializing_the_prefix() {
    let bytes = archive();
    let end = bytes.len() - 22;
    let mut footer = bytes[end..].to_vec();
    let start = u32::from_le_bytes(footer[16..20].try_into().unwrap()) as usize;
    let mut tail = bytes[start..end].to_vec();
    let directory_size = tail.len() as u64;
    let offset = 1u64 << 34;
    tail.extend(b"PK\x06\x06");
    tail.extend(44u64.to_le_bytes());
    tail.extend(45u16.to_le_bytes());
    tail.extend(45u16.to_le_bytes());
    tail.extend([0; 8]);
    for value in [2, 2, directory_size, offset] {
        tail.extend(value.to_le_bytes());
    }
    tail.extend(b"PK\x06\x07");
    tail.extend([0; 4]);
    tail.extend((offset + directory_size).to_le_bytes());
    tail.extend(1u32.to_le_bytes());
    footer[16..20].fill(0xff);
    tail.extend(footer);
    // Include the ZIP reader's footer search window, without local headers.
    let total = offset + tail.len() as u64;
    let mut window = vec![0; 262144 - tail.len()];
    window.extend(tail);
    let preview = DirectoryPreview::from_tail(&window, total, Limits::default()).unwrap();
    assert_eq!(preview.entries, 2);
    assert!(preview.has_manifest);
    assert!(preview.contains(WEIGHT));
}
