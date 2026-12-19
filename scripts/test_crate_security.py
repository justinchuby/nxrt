"""Regression tests for the pre-Cargo check and the release trust boundary."""
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import check_internal_sources as sources
import publish_crates as release


class Sources(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "repo"
        for name in ("a", "b"):
            folder = self.root / name
            folder.mkdir(parents=True)
            (folder / "Cargo.toml").write_text(
                f'[package]\nname="nxrt-{name}"\nversion.workspace=true\n'
            )
        (self.root / "Cargo.toml").write_text(
            '[workspace]\nmembers=["a","b"]\n[workspace.package]\nversion="1.0.0"\n'
            '[workspace.dependencies]\nlocal={package="nxrt-b",path="b",version="=1.0.0"}\n'
        )
        (self.root / "Cargo.lock").write_text(
            '[[package]]\nname="nxrt-a"\n[[package]]\nname="nxrt-b"\n'
        )

    def append(self, path, text):
        with (self.root / path).open("a") as f:
            f.write(text + "\n")

    def test_inherited_and_optional(self):
        self.append("a/Cargo.toml", "[dependencies]\nlocal={workspace=true,optional=true}")
        self.assertEqual(sources.check(self.root), (2, 1))

    def test_remote_and_wrong_package(self):
        self.append("a/Cargo.toml", """
[target.'cfg(unix)'.build-dependencies]
renamed={package="nxrt-b",version="=1.0.0"}
[dev-dependencies]
nxrt-b={path="."}
[dependencies]
nxrt_unregistered="1"
""")
        with self.assertRaises(ValueError) as caught:
            sources.check(self.root)
        for label in ("renamed", "dev-dependencies", "nxrt_unregistered"):
            self.assertIn(label, str(caught.exception))

    def test_renamed_patch(self):
        self.append("Cargo.toml", '[patch.crates-io]\nalias={package="nxrt-b",path="b"}')
        with self.assertRaisesRegex(ValueError, "override"):
            sources.check(self.root)

    def test_loose_version(self):
        self.append("a/Cargo.toml", '[dependencies]\nnxrt-b={path="../b",version="1"}')
        with self.assertRaisesRegex(ValueError, "must pin"):
            sources.check(self.root)

    def test_unused_workspace_source(self):
        self.append("Cargo.toml", 'nxrt-b={git="https://example.invalid/b"}')
        with self.assertRaisesRegex(ValueError, "workspace path"):
            sources.check(self.root)

    def test_lockfile_second_copy(self):
        self.append("Cargo.lock", '[[package]]\nname="nxrt-b"\nsource="registry+example"')
        with self.assertRaisesRegex(ValueError, "external"):
            sources.check(self.root)

    def test_symlink_escape(self):
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        self.append("Cargo.toml", 'nxrt-b={path="escape"}')
        with self.assertRaisesRegex(ValueError, "escapes"):
            sources.check(self.root)


class Registry(unittest.TestCase):
    owners = {"users": [{"id": release.OWNER_ID, "kind": "user"}]}
    row = dict(crate="nxrt-a", num="1.0.0", yanked=False,
               published_by={"id": release.OWNER_ID})

    @patch("time.time", return_value=0)
    def test_retry_after(self, now):
        msg = "429 Too Many Requests. Try again after Thu, 01 Jan 1970 00:05:00 GMT and see"
        self.assertEqual(release.retry_delay(msg, 0), 320)
        self.assertEqual(release.retry_delay("rate limited", 1), 240)
        self.assertEqual(release.retry_delay("index lag", 0), 10)

    @patch("subprocess.run")
    def test_same_version_rebuild_uses_new_local_registry(self, run):
        for _ in range(2):
            release.verify_packages(["nxrt-a", "nxrt-b"])
        targets = set()
        for call in run.call_args_list:
            argv = call.args[0]
            self.assertIn("--locked", argv)
            self.assertNotIn("--no-verify", argv)
            targets.add(argv[argv.index("--target-dir") + 1])
        self.assertEqual(len(targets), 2)

    def test_upload_requires_token_and_matching_tag(self):
        for ref, token in ((self.tag(), ""), ("refs/heads/main", "test"),
                           ("refs/tags/v0.0.0", "test")):
            with self.subTest(ref=ref), patch.dict(
                os.environ, CARGO_REGISTRY_TOKEN=token, GITHUB_REF=ref
            ), patch.object(release, "cargo_metadata", return_value={"packages": []}), patch.object(
                release, "validate_publish_order", return_value=([], 0)
            ), patch("sys.argv", ["publish_crates.py", "upload"]), patch.object(
                release, "preflight"
            ) as preflight:
                with self.assertRaises(release.ReleaseError):
                    release.main()
                preflight.assert_not_called()

    def test_cannot_skip_foreign_or_yanked_version(self):
        for change in ({"published_by": {"id": 1}}, {"yanked": True},
                       {"num": "2.0.0"}, {"crate": "other"}, {"published_by": None}):
            with self.subTest(change=change), patch.object(
                release, "lookup", side_effect=[self.owners, {"version": self.row | change}]
            ), self.assertRaises(release.ReleaseError):
                release.verified("nxrt-a", "1.0.0")

    def test_foreign_owner_stops_whole_batch_before_upload(self):
        with patch.object(release, "lookup", side_effect=[
            None, {"users": [{"id": 1, "kind": "user"}]}
        ]), patch.object(release, "publish") as upload, patch.object(
            release, "cargo_metadata", return_value={"packages": []}
        ), patch.object(release, "validate_publish_order", return_value=([], 0)), patch.dict(
            os.environ, CARGO_REGISTRY_TOKEN="test", GITHUB_REF=self.tag()
        ), patch("sys.argv", ["publish_crates.py", "upload"]):
            with self.assertRaisesRegex(release.ReleaseError, "owners"):
                release.main()
            upload.assert_not_called()

    def tag(self):
        data = release.tomllib.loads((release.ROOT / "Cargo.toml").read_text())
        return "refs/tags/v" + data["workspace"]["package"]["version"] + "-crates-only"

    @patch("time.sleep")
    def test_only_recognized_404_means_missing(self, sleep):
        def missing(body):
            return HTTPError("url", 404, "missing", {}, io.BytesIO(body))
        with patch("urllib.request.urlopen", side_effect=[
            missing(b'{"errors":[{"detail":"crate `nxrt-a` does not exist"}]}'),
            missing(b'{"errors":[{"detail":"missing endpoint"}]}'),
        ]):
            self.assertIsNone(release.lookup("nxrt-a", "owners"))
            with self.assertRaises(release.ReleaseError):
                release.lookup("nxrt-a", "owners")

    @patch("time.sleep")
    @patch("subprocess.run")
    def test_resume_and_ambiguous_upload(self, run, sleep):
        run.return_value = subprocess.CompletedProcess([], 1, stdout="network failure")
        with patch.object(release, "lookup", side_effect=[
            None, self.owners, {"version": self.row}, self.owners, {"version": self.row}
        ]):
            release.publish("nxrt-a", "1.0.0")
            release.publish("nxrt-a", "1.0.0")
        run.assert_called_once()

    @patch("time.sleep")
    @patch("subprocess.run")
    def test_success_requires_published_record(self, run, sleep):
        run.return_value = subprocess.CompletedProcess([], 0, stdout="ok")
        with patch.object(release, "lookup", return_value=None):
            with self.assertRaisesRegex(release.ReleaseError, "could not be verified"):
                release.publish("nxrt-a", "1.0.0")
        run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
