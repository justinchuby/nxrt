import unittest
from pathlib import Path

from verify_documented_env_vars import historical_setting
from verify_env_var_registry import collect_reads, legacy_keys, manifest_keys, registry_errors


class ReaderTests(unittest.TestCase):
    def test_rust_read_syntax_and_scopes(self):
        reads = collect_reads({
            Path("crates/nxrt-runtime-config/src/lib.rs"): '''
                const SWITCH: &str = "NXRT_SWITCH";
                let a = env_bool(&lookup, SWITCH, false);
                let b = lookup("NXRT_LOOKUP");
            ''',
            Path("crates/nxrt-ep-cuda/src/config.rs"): '''
                use std::env::{var_os as read, var};
                let a = read(nxrt_runtime_config::SWITCH);
                let b = var(r#"NXRT_RAW"#);
                let c = crate::bench_tuning::var("ONNX_GENAI_EXPERIMENT");
                let d = ["NXRT_FIRST", "NXRT_SECOND"].iter()
                    .any(|key| { std::env::var(key).is_ok() });
            ''',
            Path("crates/nxrt-server/src/cli.rs"): '''
                #[arg(
                    long, env = "NXRT_CLAP_DERIVE",
                )]
                use_feature: bool,
                let arg = Arg::new("source").env(required.then_some("NXRT_CLAP_BUILDER"));
            ''',
        })
        self.assertEqual(set(reads), {
            ("NXRT_SWITCH", "nxrt-runtime-config", "runtime"),
            ("NXRT_LOOKUP", "nxrt-runtime-config", "runtime"),
            ("NXRT_SWITCH", "nxrt-ep-cuda", "runtime"),
            ("NXRT_RAW", "nxrt-ep-cuda", "runtime"),
            ("ONNX_GENAI_EXPERIMENT", "nxrt-ep-cuda", "experiment"),
            ("NXRT_FIRST", "nxrt-ep-cuda", "runtime"),
            ("NXRT_SECOND", "nxrt-ep-cuda", "runtime"),
            ("NXRT_CLAP_DERIVE", "nxrt-server", "runtime"),
            ("NXRT_CLAP_BUILDER", "nxrt-server", "runtime"),
        })

    def test_references_writes_and_test_sources_are_not_runtime_reads(self):
        read = 'std::env::var("NXRT_NOT_SHIPPED")'
        self.assertEqual(collect_reads({
            Path("crates/nxrt-server/src/main.rs"): r'''
                // std::env::var("NXRT_LINE")
                /* /* nested */ std::env::var("NXRT_BLOCK") */
                let sample = r#"std::env::var("NXRT_SAMPLE")"#;
                let name = "NXRT_NAME";
                std::env::set_var("NXRT_WRITER", "1");
                std::process::Command::new("app").env("NXRT_CHILD", "1");
                option_env!("NXRT_BUILD");
                #[cfg(test)]
                mod tests { fn f() { std::env::var("NXRT_UNIT"); } }
                #[cfg(all(test, unix))]
                #[ignore = "requires a fixture"]
                fn f() { std::env::var("NXRT_NESTED"); }
                #[cfg(feature = "device-test-probe")]
                fn probe() { std::env::var("NXRT_PROBE"); }
                #[cfg(test)]
                mod oddly_named_fixture;
            ''',
            Path("crates/nxrt-server/src/oddly_named_fixture.rs"): read,
            Path("crates/nxrt-server/build.rs"): read,
            Path("crates/nxrt-server/benches/profile.rs"): read,
            Path("crates/nxrt-server/src/placement_tests/device.rs"): read,
            Path("crates/nxrt-server/tests/config.rs"): read,
            Path("crates/nxrt-bench/src/main.rs"): read,
            Path("crates/nxrt-ort-testkit/src/lib.rs"): read,
        }), {})

    def test_visible_modules_require_a_test_guard_to_exclude_descendants(self):
        child = Path("crates/nxrt-server/src/graph/replay/controls/timing.rs")
        for visibility in ("", "pub ", "pub(crate) ", "pub(in crate::graph) "):
            for guard in ("", "#[cfg(all(test, unix))]"):
                with self.subTest(visibility=visibility, guard=guard):
                    found = collect_reads({
                        Path("crates/nxrt-server/src/graph.rs"): f"{guard}\n{visibility}mod replay;",
                        child: 'fn runs() { std::env::var("NXRT_RUNS"); }',
                    })
                    self.assertEqual(set(found), set() if guard else {("NXRT_RUNS", "nxrt-server", "runtime")})

    def test_native_reads_use_patch_additions_and_keep_line_numbers(self):
        reads = collect_reads({
            Path("crates/nxrt-ep-drift/native/metal.mm"): '''
                const auto timing = std::getenv("NXRT_METAL_TIMING");
                // getenv("NXRT_COMMENT");
                auto kernel = R"(getenv("NXRT_SHADER"))";
            ''',
            Path("crates/nxrt-ep-drift/native/upstream.patch"): '''--- a/x.cc
+++ b/x.cc
-getenv("NXRT_REMOVED");
 getenv("NXRT_UPSTREAM");
+getenv(
+    "NXRT_PATCHED");
''',
        })
        self.assertEqual(reads, {
            ("NXRT_METAL_TIMING", "nxrt-ep-drift", "runtime"):
                {"crates/nxrt-ep-drift/native/metal.mm:2"},
            ("NXRT_PATCHED", "nxrt-ep-drift", "runtime"):
                {"crates/nxrt-ep-drift/native/upstream.patch:6"},
        })

    def test_packaged_python_reads_but_not_writes(self):
        reads = collect_reads({
            Path("crates/nxrt-cli/python/nxrt_server/__init__.py"): '''
import os
from os import getenv as read
read("NXRT_GETENV")
os.environ.get("NXRT_GET")
os.environ["NXRT_INDEX"]
if "NXRT_MEMBER" in os.environ:
    os.environ["NXRT_WRITE"] = "1"
            ''',
            Path("python/nxrt-ep-cpu/setup.py"): 'os.getenv("NXRT_BUILD")',
        })
        self.assertEqual({name for name, _, _ in reads},
                         {"NXRT_GETENV", "NXRT_GET", "NXRT_INDEX", "NXRT_MEMBER"})


class RegistryTests(unittest.TestCase):
    def test_repair_duplicate_registration_in_base(self):
        row = {"name": "NXRT_LOG", "owner": "nxrt", "scope": "runtime",
               "purpose": "Log allocations", "default": "Off"}
        base = {"legacy": {"nxrt": ["NXRT_OLD"]}, "registered": [row, row]}
        with self.assertRaisesRegex(ValueError, "duplicate registration"):
            manifest_keys(base)
        self.assertEqual(legacy_keys(base), {("NXRT_OLD", "nxrt", "runtime")})
        with self.assertRaisesRegex(ValueError, "duplicate legacy"):
            legacy_keys({"legacy": {"nxrt": ["NXRT_OLD", "NXRT_OLD"]}})

    def test_reports_preserve_measurements_without_enabling_stale_guides(self):
        report = Path("benchmarks/2026-08-01-decode.md")
        current = Path("benchmarks/README.md")
        readers = {"NXRT_TRACE": {"crates/nxrt-tracer/src/lib.rs"}}
        self.assertTrue(historical_setting("ONNX_GENAI_TRACE", report, readers))
        self.assertFalse(historical_setting("NXRT_EXEC_PHASE_PROFILE", report, readers))
        readers["NXRT_PROFILE"] = {"crates/nxrt-tracer/src/profile.rs"}
        self.assertTrue(historical_setting("NXRT_EXEC_PHASE_PROFILE", report, readers))
        self.assertFalse(historical_setting("NXRT_EXEC_PHASE_PROFILE", current, readers))
        self.assertFalse(historical_setting("NXRT_PROFILE_OPS", current, readers))
        self.assertFalse(historical_setting("ONNX_GENAI_TRACE", current, readers))
        self.assertFalse(historical_setting("ONNX_GENAI_UNKNOWN", report, readers))
        self.assertTrue(historical_setting("ONNX_GENAI_CPU_MM_INT4_GEBP", report, readers))
        self.assertFalse(historical_setting("ONNX_GENAI_CPU_MM_INT4_GEBP", current, readers))

    def test_rename_keeps_legacy_owner_and_rejects_retired_readers(self):
        old = ("ONNX_GENAI_TRACE", "nxrt-tracer", "runtime")
        new = ("NXRT_TRACE", "nxrt-tracer", "runtime")
        moved = ("NXRT_TRACE", "nxrt-other", "runtime")
        source = {"crates/nxrt-tracer/src/lib.rs:1"}
        self.assertEqual(registry_errors({new: source}, {new}, set(), {old}), [])
        self.assertIn("new legacy entry", registry_errors({moved: source}, {moved}, set(), {old})[0])
        self.assertIn("retired prefix", registry_errors({old: source}, set(), {old})[0])

    def test_unknown_stale_and_wrong_scope_are_reported_with_evidence(self):
        reads = {
            ("NXRT_NEW", "nxrt-a", "runtime"): {"crates/nxrt-a/src/lib.rs:3"},
            ("NXRT_EXPERIMENT", "nxrt-a", "runtime"): {"crates/nxrt-a/src/lib.rs:8"},
        }
        legacy = {("NXRT_STALE", "nxrt-a", "runtime")}
        registered = {("NXRT_EXPERIMENT", "nxrt-a", "experiment")}
        errors = registry_errors(reads, legacy, registered)
        self.assertEqual(len(errors), 4)
        self.assertTrue(any("NXRT_NEW" in error and "lib.rs:3" in error for error in errors))
        self.assertTrue(any("NXRT_STALE" in error and "no matching reader" in error for error in errors))
        self.assertTrue(any("NXRT_EXPERIMENT (nxrt-a, runtime)" in error for error in errors))

    def test_legacy_additions_fail_even_if_the_source_matches(self):
        old = ("NXRT_OLD", "nxrt-a", "runtime")
        entry = ("NXRT_ADDED", "nxrt-a", "runtime")
        reads = {entry: {"crates/nxrt-a/src/lib.rs:2"}}
        self.assertIn("new legacy entry", registry_errors(reads, {entry}, set(), {old})[0])
        self.assertEqual(registry_errors(reads, set(), {entry}, {old}), [])

    def test_registered_readers_require_purpose_default_and_experiment_retirement(self):
        row = dict(name="NXRT_EXPERIMENT", owner="nxrt-a", scope="experiment",
                   purpose="Compare two kernels", default="unset; keep the proven kernel",
                   retirement="Remove after the compare-and-select policy passes parity.")
        data = {"legacy": {}, "registered": [row]}
        self.assertEqual(manifest_keys(data), (set(), {("NXRT_EXPERIMENT", "nxrt-a", "experiment")}))
        for field in ("purpose", "default", "retirement"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, repr(field)):
                manifest_keys({"legacy": {}, "registered": [{**row, field: ""}]})


if __name__ == "__main__":
    unittest.main()
