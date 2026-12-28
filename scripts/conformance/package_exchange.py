"""Transfer only synthetic Native fixtures between independent test builds."""

import argparse
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path

PAIR = "packaged_context::tests::captured_device_stage_reloads_from_one_archive_in_a_fresh_process"
MIXED = "invoke::slots::workflow::package::mixed::cold_restart_rebinds_mixed_slots_after_package_relocation"
FILES = (
    "aot/warmed.nxrtpackage",
    "aot/wrapper.sha256",
    "mixed/moved.nxrtpackage",
    "mixed/committed",
)
LIMIT = 1 << 20


def fingerprint(root: Path, snapshot: Path | None = None) -> str:
    """Bind each length and payload in fixed order, ignoring other files."""
    h = hashlib.sha256()
    for name in FILES:
        with (root / name).open("rb") as f:
            data = f.read(LIMIT + 1)
        if not 0 < len(data) <= LIMIT:
            raise SystemExit(
                f"Expected 1..{LIMIT} bytes in {name}, regenerate the exchange"
            )
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)
        if snapshot is not None:
            path = snapshot / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
    return h.hexdigest()


def run(cargo: bool, case: str, marker: str, **options: str | Path) -> None:
    if cargo:
        target = ["--lib"] if case == PAIR else ["--test", "state_kv_pages"]
        command = ["cargo", "test", "--locked", "-p", "nxrt-engine", *target, "--"]
    else:
        suffix = "" if case == PAIR else "-state_kv_pages"
        command = [f"bazel-bin/_nxrt-engine-test{suffix}"]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NXRT_")}
    env.update(
        options, NXRT_ORT_LIB="/nonexistent/nxrt-no-ort", RUST_MIN_STACK="16777216"
    )
    proc = subprocess.run(
        [*command, "--exact", case, "--nocapture", "--test-threads=1"],
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    print(proc.stdout, end="")
    if (
        proc.returncode
        or "test result: ok. 1 passed;" not in proc.stdout
        or marker not in proc.stdout
    ):
        raise SystemExit(
            f"{case} did not verify {marker!r}, check test names and rebuild both hosts"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("produce", "receive"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", help="trusted producer exchange digest for receive")
    parser.add_argument(
        "--cargo", action="store_true", help="use Cargo instead of built Bazel tests"
    )
    args = parser.parse_args()
    root = args.directory.absolute()
    print(f"{args.mode} on {platform.system()} {platform.machine()}", flush=True)
    if args.mode == "produce":
        if args.sha256 is not None or root.exists():
            parser.error("produce requires a new directory and no input digest")
        root.mkdir(mode=0o700)
        run(args.cargo, PAIR, PAIR, NXRT_TEST_PAIR_EXPORT=root / "aot")
        run(args.cargo, MIXED, MIXED, NXRT_TEST_COLD_RESTART_EXPORT=root / "mixed")
        print(f"exchange_sha256={fingerprint(root)}")
        return

    if not args.sha256:
        parser.error("receive requires --sha256 from the trusted producer")
    with tempfile.TemporaryDirectory() as directory:
        snapshot = Path(directory)
        if fingerprint(root, snapshot) != args.sha256:
            raise SystemExit(
                "Exchange digest mismatch, check producer and transfer before loading"
            )
        run(
            args.cargo,
            PAIR,
            "received both compiler profiles and verified independent state",
            NXRT_TEST_PAIR_ARCHIVE=snapshot / "aot/warmed.nxrtpackage",
            NXRT_TEST_PAIR_WRAPPER_DIGEST=(snapshot / "aot/wrapper.sha256").read_text(
                "ascii"
            ),
        )
        run(
            args.cargo,
            MIXED,
            "mixed slots verified",
            NXRT_TEST_COLD_RESTART_DIRECTORY=snapshot / "mixed",
        )


if __name__ == "__main__":
    main()
