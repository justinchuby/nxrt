"""Compare static Diffusers constructor references and Native workflow test results."""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path

BASELINE = Path(__file__).with_name("diffusers_inventory.json")
# Auxiliary modules exported alongside transformer and U-Net backbones.
AUXILIARY = {
    "MotionAdapter",
    "MiniMaxMusic3RVQDepthDecoder",
    "DualTransformer2DModel",
    "TransformerTemporalModel",
}


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def exports(directory: Path) -> dict[str, str]:
    """Public relative imports, including the TYPE_CHECKING branch."""
    return {
        alias.name: node.module
        for node in ast.walk(parse(directory / "__init__.py"))
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module
        for alias in node.names
    }


def inventory(source: Path) -> dict[str, set[str]]:
    models = {
        name
        for name, module in exports(source / "models").items()
        if module in {"transformers", "unets"} and name not in AUXILIARY
    }
    directory = source / "pipelines"
    public = exports(directory)
    parents = {}
    annotations = {}
    for path in sorted(directory.rglob("*.py")):
        if path.name == "__init__.py":
            continue
        for cls in parse(path).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            parents[cls.name] = [ast.unparse(b).split(".")[-1] for b in cls.bases]
            init = next(
                (
                    n
                    for n in cls.body
                    if isinstance(n, ast.FunctionDef) and n.name == "__init__"
                ),
                None,
            )
            if init is not None:
                args = init.args
                annotations[cls.name] = {
                    word
                    for arg in args.posonlyargs + args.args + args.kwonlyargs
                    if arg.annotation
                    for word in re.findall(r"\b[A-Z]\w*", ast.unparse(arg.annotation))
                }

    pipelines = {"DiffusionPipeline"}
    while (
        more := {n for n, bases in parents.items() if pipelines.intersection(bases)}
        - pipelines
    ):
        pipelines.update(more)

    references = defaultdict(set)
    for name in sorted(pipelines.intersection(public)):
        if public[name] == "deprecated":
            continue
        # Inherit the first pipeline base constructor. Explicit empty
        # constructors must override inherited annotations.
        base = name
        seen = set()
        while base not in annotations and base != "DiffusionPipeline":
            if base in seen:
                raise ValueError(f"cyclic pipeline inheritance at {base}")
            seen.add(base)
            base = next(b for b in parents[base] if b in pipelines)
        for model in models.intersection(annotations.get(base, ())):
            references[model].add(name)
    return dict(references)


def drift(classes: dict, found: dict[str, set[str]]) -> list[str]:
    changes = []
    for name in sorted(classes.keys() | found.keys()):
        expected = set(classes.get(name, {}).get("pipelines", []))
        actual = found.get(name, set())
        for sign, delta in [("-", expected - actual), ("+", actual - expected)]:
            if delta:
                changes.append(f"{sign} {name} {' '.join(sorted(delta))}")
    return changes


def check_log(classes: dict, log: str) -> list[str]:
    passed = set(
        re.findall(r"^test tests::workflow::(\S+) \.\.\. ok$", log, re.MULTILINE)
    )
    problems = []
    if (
        not re.search(r"^test result: ok\.", log, re.MULTILINE)
        or "test result: FAILED" in log
    ):
        problems.append("Expected a complete passing importer test log")
    for name, record in classes.items():
        test = record["workflow"]
        if test is not None and test not in passed:
            problems.append(f"{name} missing passing workflow {test}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Local upstream src/diffusers directory"
    )
    parser.add_argument("--test-log", type=Path, help="Importer Bazel test.log")
    args = parser.parse_args()
    if not args.source and not args.test_log:
        parser.error("provide --source, --test-log or both")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    classes = baseline["classes"]
    missing = [name for name, entry in classes.items() if entry["workflow"] is None]
    print(f"Baseline {baseline['revision']} with {len(classes)} classes")
    for name in missing:
        print(f"No registered workflow for {name}")
    problems = []
    if args.source:
        found = inventory(args.source)
        print(
            f"Found {len(found)} classes and {sum(map(len, found.values()))} references"
        )
        problems.extend(drift(classes, found))
    if args.test_log:
        problems.extend(check_log(classes, args.test_log.read_text(encoding="utf-8")))
        print(
            f"Checked workflow registrations for {len(classes) - len(missing)} classes"
        )
    for problem in problems:
        print(problem)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
