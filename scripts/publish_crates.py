"""Preflight and publish the checked workspace in dependency order.

Only the upload job receives a token. The separate verification job builds
the whole release with Cargo's temporary local registry before any upload.
"""
from __future__ import annotations

import argparse
from email.utils import parsedate_to_datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request

import check_internal_sources
from check_publish_order import ROOT, cargo_metadata, published_order, validate_publish_order

# crates.io user ID, not a display name or GitHub account ID. Review owner
# transfers explicitly before trusting another publisher or owner.
OWNER_ID = 432636  # justinchuby
API = "https://crates.io/api/v1/crates/"
USER_AGENT = "nxrt-release (https://github.com/justinchuby/nxrt)"


class ReleaseError(RuntimeError):
    pass


def lookup(name: str, suffix: str) -> dict | None:
    request = urllib.request.Request(API + name + "/" + suffix,
                                     headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(5):
        time.sleep(1.05)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            with exc:
                if exc.code == 404:
                    # A missing endpoint, proxy error or HTML 404 is not proof of absence.
                    expected = (f"crate `{name}` does not exist" if suffix == "owners"
                                else f"crate `{name}` does not have a version `{suffix}`")
                    if json.load(exc).get("errors") == [{"detail": expected}]:
                        return None
                if exc.code != 429 and exc.code < 500:
                    raise ReleaseError(f"{name}/{suffix}: unexpected HTTP {exc.code}. Check crates.io.") from exc
        except (TimeoutError, urllib.error.URLError):
            pass
        time.sleep(5 * 2**attempt)
    raise ReleaseError(f"{name}/{suffix}: registry unavailable. Check connectivity and retry.")


def verified(name: str, version: str) -> bool:
    owners = lookup(name, "owners")
    if owners is None:
        return False
    users = owners.get("users")
    if not isinstance(users, list) or len(users) != 1 or users[0].get("kind") != "user" or users[0].get("id") != OWNER_ID:
        raise ReleaseError(f"{name}: unexpected crates.io owners. Review ownership before publishing.")
    record = lookup(name, version)
    if record is None:
        return False
    row = record.get("version") or {}
    if (row.get("crate") != name or row.get("num") != version
            or row.get("yanked") is not False
            or (row.get("published_by") or {}).get("id") != OWNER_ID):
        raise ReleaseError(f"{name} {version}: untrusted publisher, wrong version or yanked crate. "
                           "Check the release record before continuing.")
    return True


def preflight(order: list[str], version: str) -> None:
    for name in order:
        state = "verified" if verified(name, version) else "pending"
        print(f"{name} {version} {state}", flush=True)


def retry_delay(output: str, attempt: int) -> float:
    """Wait for the registry's retry window when publishing many new names."""
    msg = output.lower()
    if not re.search(r"too many|rate.?limit|\b429\b", msg):
        return 10
    match = re.search(r"try again after (.+?)(?: and see|\.\s|$)", output, re.I | re.M)
    if match:
        try:
            retry = parsedate_to_datetime(match[1])
            if retry.tzinfo is not None:
                return max(10, retry.timestamp() - time.time() + 20)
        except (ValueError, OverflowError):
            pass
    return min(120 * 2**attempt, 900)


def publish(name: str, version: str) -> None:
    # Recheck even after the batch preflight. Never infer success from a
    # process exit code, a duplicate-version error or an HTTP 200 alone.
    if verified(name, version):
        print(f"Already verified {name} {version}", flush=True)
        return
    for attempt in range(7):
        print(f"Publishing {name} {version} (attempt {attempt + 1})", flush=True)
        # cargo package already built the archives on a separate runner.
        # Do not execute package build scripts on the runner with credentials.
        result = subprocess.run(
            ["cargo", "publish", "--locked", "--no-verify", "--registry", "crates-io", "-p", name],
            cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        print(result.stdout, flush=True)
        for delay in (2, 8, 20):
            time.sleep(delay)
            if verified(name, version):
                print(f"Verified {name} {version}", flush=True)
                return
        if result.returncode == 0:
            break
        if attempt < 6:
            delay = retry_delay(result.stdout, attempt)
            print(f"Waiting {delay:.0f}s before retrying {name}", flush=True)
            time.sleep(delay)
    raise ReleaseError(f"{name} {version}: publication could not be verified. "
                       "Inspect crates.io and rerun the same release after resolving the failure.")


def verify_packages(order: list[str]) -> None:
    # Cargo keys unpacked local registry sources by path, name and version.
    # Two revisions of the same prerelease must never share that cache.
    args = [arg for name in order for arg in ("-p", name)]
    with tempfile.TemporaryDirectory(prefix="nxrt-release-") as target:
        subprocess.run(
            ["cargo", "package", "--locked", "--target-dir", target, *args],
            cwd=ROOT, check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "verify", "upload"])
    action = parser.parse_args().action
    check_internal_sources.check(ROOT)
    order = published_order()
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"]["version"]
    metadata = cargo_metadata()
    problems, _ = validate_publish_order(order, metadata)
    if problems or not order:
        raise ReleaseError("Invalid publication order. " + " ".join(problems))
    if any(p["version"] != version for p in metadata["packages"] if p["name"] in order):
        raise ReleaseError("Version mismatch. Align the published crates with the workspace version.")
    if action == "upload":
        if not os.environ.get("CARGO_REGISTRY_TOKEN"):
            raise ReleaseError("Missing CARGO_REGISTRY_TOKEN. Configure the crates environment.")
        tag = f"refs/tags/v{version}"
        if os.environ.get("GITHUB_REF") not in {tag, tag + "-crates-only"}:
            raise ReleaseError(f"Use tag v{version} or v{version}-crates-only for this release.")
    preflight(order, version)
    if action == "verify":
        verify_packages(order)
    elif action == "upload":
        for name in order:
            publish(name, version)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Crate release stopped. {exc}")
