"""Compare static Diffusers constructor references and Native workflow test results."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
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


def workflow_tests(classes: dict) -> list[str]:
    return sorted({r["workflow"] for r in classes.values() if r["workflow"]})


def precision_summary(log: str) -> str:
    # Only failing comparisons emit records. These counts
    # describe that sample only, never all values in the registered models.
    reports = [
        json.loads(row)
        for row in re.findall(r"^inventory precision: (\{.*\})$", log, re.MULTILINE)
    ]
    if not reports:
        return ""
    total = sum(row["count"] for row in reports)
    failures = sum(row["failures"] for row in reports)
    nonfinite = sum(row["nonfinite"] for row in reports)
    unreachable = sum(row["misses_outside_fp16_reach"] for row in reports)
    reachable = sum(row["misses_within_fp16_reach"] for row in reports)
    return (
        f"Failing reference vectors: {len(reports)}, {failures}/{total} values failed, "
        f"{nonfinite} nonfinite pairs. Across finite pairs: {unreachable} failures "
        f"outside FP16 tolerance, {reachable} failures where nearest FP16 passes."
    )


def check_placements(classes: dict, log: str, routes: dict) -> list[str]:
    # libtest --show-output separates captured output from the status lines.
    # A CPU-only binary still passes its assertions but has no route evidence.
    sections = re.split(r"^---- (\S+) stdout ----$", log, flags=re.MULTILINE)
    observed = set()
    expected = {f"{k}={v['provider']}" for k, v in routes.items()}
    seen = set()
    problems = []
    for name, output in zip(sections[1::2], sections[2::2]):
        for row in re.findall(
            r"^inventory placement: .+\[([^\n]+)\]$", output, re.MULTILINE
        ):
            pairs = set(row.split(", "))
            if pairs - expected:
                problems.append(
                    f"{name} unexpected plugin assignments: {sorted(pairs - expected)}"
                )
            seen.update(pairs)
            observed.add(name)
    if seen and expected - seen:
        problems.append(f"Unused plugin assignments: {sorted(expected - seen)}")
    return problems + [
        f"Missing plugin placement for {test}"
        for test in workflow_tests(classes)
        if f"tests::workflow::{test}" not in observed
    ]


def run_plugins(classes: dict, binary: Path, routes: Path) -> list[str]:
    cases = [f"tests::workflow::{name}" for name in workflow_tests(classes)]
    result = subprocess.run(
        [
            str(binary.resolve(strict=True)),
            "--test-threads=1",
            "--show-output",
            "--exact",
            *cases,
        ],
        env={
            "RUST_MIN_STACK": "16777216",
            **os.environ,
            "NXRT_DIFFUSERS_TEST_ROUTES": str(routes.resolve(strict=True)),
        },
        stdout=subprocess.PIPE,
        # Native EP diagnostics bypass libtest capture. Inherit stderr so they
        # cannot split status lines or supply placement evidence on stdout.
        text=True,
        check=False,
    )
    print(result.stdout, end="")
    if summary := precision_summary(result.stdout):
        print(summary)
    problems = check_log(classes, result.stdout) + check_placements(
        classes,
        result.stdout,
        json.loads(routes.read_text(encoding="utf-8"))["components"],
    )
    if result.returncode:
        problems.append(f"Importer tests exited with status {result.returncode}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Local upstream src/diffusers directory"
    )
    parser.add_argument("--test-log", type=Path, help="Importer Bazel test.log")
    parser.add_argument(
        "--test-binary", type=Path, help="Run registered importer tests"
    )
    parser.add_argument(
        "--routes", type=Path, help="Trusted named component plugin routes"
    )
    args = parser.parse_args()
    if bool(args.test_binary) != bool(args.routes):
        parser.error("provide --test-binary and --routes together")
    if not (args.source or args.test_log or args.test_binary):
        parser.error("provide --source, --test-log or --test-binary with --routes")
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
        log = args.test_log.read_text(encoding="utf-8")
        if summary := precision_summary(log):
            print(summary)
        problems.extend(check_log(classes, log))
        print(
            f"Checked workflow registrations for {len(classes) - len(missing)} classes"
        )
    if args.test_binary:
        problems.extend(run_plugins(classes, args.test_binary, args.routes))
    for problem in problems:
        print(problem)
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
