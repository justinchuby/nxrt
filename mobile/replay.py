"""Project an explicitly shared report into allowlisted standalone runner arguments."""

import hashlib
import json
import os
import sys
from pathlib import Path

FIXTURES = Path(__file__).parent / "native"


def stage_mnist(source, directory):
    # Read a bounded snapshot once so the copy is exactly what was verified.
    with Path(source).open("rb") as stream:
        data = stream.read(26144)
    if len(data) != 26143 or hashlib.sha256(data).hexdigest() != (
        "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"
    ):
        raise ValueError
    (directory / "mnist-12.onnx").write_bytes(data)


class ReplayError(ValueError):
    """Static, share-safe guidance. Never echo caller-provided report contents."""


def arguments(report):
    if report["schema"] != "nxrt.mobile.run.v7":
        raise ReplayError("Export a v7 Lab comparison with host samples for both sessions.")
    recipe = report["replay"]
    if set(recipe) != {"recipe", "maxLoadBytes"}:
        raise ValueError
    suffix = {"external-zero-v1": "", "mnist-zero-v1": "-mnist"}[recipe["recipe"]]
    policy = {"Automatic": "auto", "CPU only": "cpu"}[report["requestedPlacement"]]
    size = recipe["maxLoadBytes"]
    # A standalone comparison has one fixed grant. Recheck all four samples,
    # even if the caller supplied a hand-edited status or recipe.
    reference = report["cpuReference"]
    limits = [session[edge]["callLimit"] for session in (report, reference) for edge in ("before", "after")]
    calls = limits[0]
    if type(size) is not int or size not in (64 << 20, 256 << 20, 1024 << 20, 2048 << 20):
        raise ValueError
    if report.get("conditionCheck") == "grantChanged" or any(
        type(value) is not int or value not in (1, 2) or value != calls for value in limits
    ):
        raise ReplayError("Replay requires one stable call limit (1 or 2). Repeat the comparison.")
    return f"{policy}-{size}-{calls}{suffix}"


def window_seconds(value):
    # Only an explicit local option can request extra work. Bound each of ten windows.
    if value not in {str(i) for i in range(31)}:
        raise ReplayError("NXRT_SUSTAIN_WINDOW_SECONDS must be 0 (disabled) or 1 through 30.")
    return int(value)


if __name__ == "__main__":
    if sys.argv[1:] == ["--window"]:
        try:
            print(window_seconds(os.environ.get("NXRT_SUSTAIN_WINDOW_SECONDS", "0")))
        except ReplayError as error:
            sys.exit(str(error))
        sys.exit(0)
    fixture = FIXTURES / "external.nxrtpackage"
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != "d396fc688622e6b3b43a2c727ca225af81d8b27697c3059eb5bbd0d17b52aaaf":
        sys.exit("Unexpected replay fixture revision")
    try:
        with open(os.environ.get("NXRT_REPLAY_REPORT", FIXTURES / "replay.json"), "rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError
        config = arguments(json.loads(data))
        if config.endswith("-mnist"):
            if not os.environ.get("NXRT_REPLAY_MNIST") or len(sys.argv) != 2:
                sys.exit("Provide the pinned local MNIST file via NXRT_REPLAY_MNIST and a staging directory")
            stage_mnist(os.environ["NXRT_REPLAY_MNIST"], Path(sys.argv[1]))
        print(config)
    except ReplayError as error:
        sys.exit(str(error))
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        sys.exit("Unsupported Lab replay configuration")
