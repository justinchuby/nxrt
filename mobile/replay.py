"""Project an explicitly shared report into allowlisted standalone runner arguments."""

import hashlib
import json
import os
import sys
from pathlib import Path

FIXTURES = Path(__file__).parent / "native"


CASES = {item["recipe"]: item for item in json.loads((FIXTURES.parent / "catalog/replay_cases.json").read_text())}
SUFFIX = {name: "" if name == "external-zero-v1" else "-" + name.split("-")[0] for name in CASES}


def recipe_for(config):
    fields = config.split("-")
    if len(fields) == 3:
        return "external-zero-v1"
    if len(fields) == 4:
        for recipe, suffix in SUFFIX.items():
            if suffix == "-" + fields[3]:
                return recipe
    raise ReplayError("Unknown Lab recipe.")


def stage_case(recipe, directory):
    # Neither the model path nor the golden outputs may come from a report.
    case = CASES[recipe]
    if SUFFIX[recipe]:
        variable = "NXRT_REPLAY_" + SUFFIX[recipe][1:].upper()
        if not os.environ.get(variable):
            raise ReplayError(f"Provide the pinned local model via {variable}.")
        source = Path(os.environ[variable])
    else:
        source = FIXTURES / "external.nxrtpackage"
    with source.open("rb") as stream:
        data = stream.read(case["bytes"] + 1)
    if len(data) != case["bytes"] or hashlib.sha256(data).hexdigest() != case["sha256"]:
        raise ReplayError("Unexpected replay model revision. Check the catalog pin.")
    if SUFFIX[recipe]:
        (directory / "replay.onnx").write_bytes(data)
    expected = json.loads((FIXTURES / "replay_outputs.json").read_text())[recipe]
    (directory / "replay-case.json").write_text(json.dumps(case | {"expected": expected}))


class ReplayError(ValueError):
    """Static, share-safe guidance. Never echo caller-provided report contents."""


def arguments(report):
    if report["schema"] != "nxrt.mobile.run.v7":
        raise ReplayError("Export a v7 Lab comparison with host samples for both sessions.")
    recipe = report["replay"]
    if set(recipe) != {"recipe", "maxLoadBytes"}:
        raise ValueError
    suffix = SUFFIX[recipe["recipe"]]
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
    try:
        with open(os.environ.get("NXRT_REPLAY_REPORT", FIXTURES / "replay.json"), "rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError
        config = arguments(json.loads(data))
        if len(sys.argv) != 2:
            raise ReplayError("Provide a staging directory.")
        stage_case(recipe_for(config), Path(sys.argv[1]))
        print(config)
    except ReplayError as error:
        sys.exit(str(error))
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        sys.exit("Unsupported Lab replay configuration")
