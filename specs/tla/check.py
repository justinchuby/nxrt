"""Run bounded TLC checks in isolation, including named counterexamples."""

import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Each change must match exactly once. A stale mutation, syntax error or
# unrelated counterexample fails the suite instead of counting as a hit.
MUTATIONS = {
    "BufferOwnership": [
        ("FreedHasNoLease", r"=> /\ ReadBuffer(op) # buffer", r"=> /\ TRUE"),
    ],
    "CollectiveOrdering": [
        ("SubmittedOnlyAdmitted", 'decision[ExecutionOf(slot)] = "admitted"', "TRUE"),
    ],
    "PressureProtocol": [
        ("CapacityConserved", "free' = free - RequestBytes(ticket)", "free' = free"),
    ],
    "CoResidency": [
        ("PinnedStaysResident", "~Pinned(model)", "TRUE"),
        (
            "ServedOnlyWhenResident",
            "Serve(model) ==\n    /\\ model \\in resident",
            "Serve(model) ==\n    /\\ TRUE",
        ),
    ],
    "ResourceAdmission": [
        ("ProgressPossible", r"/\ Safe(next)", r"/\ TRUE"),
    ],
    "StateTransaction": [
        ("AtomicStep", "base[w] = generation\n", "TRUE\n"),
        (
            "AtomicStep",
            "head' = Snapshot(w) /\\ visible' = w\n",
            "head' = [head EXCEPT ![\"cache\"] = w] /\\ visible' = w\n",
        ),
        (
            "AtomicStep",
            "child' = Snapshot(3)\n    /\\ UNCHANGED <<phase, base, staged, head,",
            "child' = Snapshot(3) /\\ head' = Snapshot(0)\n    /\\ UNCHANGED <<phase, base, staged,",
        ),
        ("ChildIsolated", "child' = head", "child' = Snapshot(1)"),
        (
            "NoLeakedPreview",
            "provisional' = provisional \\ {w}\n    /\\ UNCHANGED <<head",
            "UNCHANGED provisional\n    /\\ UNCHANGED <<head",
        ),
    ],
    "HeterogeneousDispatch": [
        ("Eligible", r"Supports(j,d) /\ HasCopy(j,d)", "TRUE"),
        ("Capacity", "Used(d) + Width(j) <= Lanes(d)", "TRUE"),
        ("UniqueOwner", "~Busy(j)", "TRUE"),
    ],
    "PlacementMigration": [
        ("ValidTable", 'route = "old" /\\ fill = "ready"', 'route = "old"'),
        ("LiveBindings", r'\A u \in Users: reader[u] # "old"', "TRUE"),
        ("LiveBindings", 'fill = "copying" /\\ Waiting = {}', 'fill = "copying"'),
        ("WithinBudget", 'fill = "absent" /\\ spare = 1', 'fill = "absent"'),
    ],
    "DistributedEpoch": [
        ("FenceHolds", 'IF phase = "open" THEN accepted', "IF TRUE THEN accepted"),
        ("Settled", "completed' = completed \\cup {r}", "UNCHANGED completed"),
        ("SafeReuse", "~retired /\\ running = {}", "~retired"),
    ],
}
NEGATIVE_CONFIGS = {
    "KvAdmission": "ProgressPossible",
    "CoResidency": "NoWastedResidency",
}


def run(module, *, expected=None, mutation=None):
    name = module + ("Unguarded" if expected and not mutation else "")
    spec = (ROOT / f"{module}.tla").read_text()
    if mutation:
        guard, fault = mutation
        if spec.count(guard) != 1:
            raise SystemExit(f"{module}: expected exactly one occurrence of {guard!r}")
        spec = spec.replace(guard, fault)
    label = f"{module}: {expected or 'positive'}"
    if mutation:
        label += f" (change {guard.splitlines()[0]})"
    print(f"Checking {label}", flush=True)
    with tempfile.TemporaryDirectory(prefix="nxrt-tlc-") as directory:
        # TLC writes trace specs beside the module even with -metadir.
        Path(directory, f"{module}.tla").write_text(spec)
        Path(directory, f"{module}.cfg").write_bytes(
            (ROOT / f"{name}.cfg").read_bytes()
        )
        result = subprocess.run(
            [
                os.environ.get("JAVA_BIN", "java"),
                "-XX:+UseParallelGC",
                "-jar",
                str(Path(os.environ["TLA2TOOLS_JAR"]).resolve()),
                "-workers",
                os.environ.get("TLC_WORKERS", "1"),
                "-config",
                f"{module}.cfg",
                f"{module}.tla",
            ],
            check=False,
            cwd=directory,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    if expected:
        pattern = rf"^Error: (?:Invariant|Action property) {expected} is violated\."
        if result.returncode > 0 and re.search(pattern, result.stdout, re.MULTILINE):
            print(f"Caught {expected}")
            return
    elif result.returncode == 0 and "Model checking completed." in result.stdout:
        print(
            next(
                line
                for line in reversed(result.stdout.splitlines())
                if "states left on queue" in line
            )
        )
        return
    raise SystemExit(f"{label} failed (exit {result.returncode})\n{result.stdout}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modules", nargs="*", help="module names, default all")
    args = parser.parse_args()
    if not os.environ.get("TLA2TOOLS_JAR"):
        parser.error("set TLA2TOOLS_JAR to the pinned TLC jar (see README.md)")
    modules = {p.stem for p in ROOT.glob("*.tla")}
    if modules != MUTATIONS.keys() | NEGATIVE_CONFIGS.keys():
        parser.error("each model needs a positive check and a negative control")
    for module in args.modules or sorted(modules):
        if module not in modules:
            parser.error(f"unknown model {module}")
        run(module)
        if module in NEGATIVE_CONFIGS:
            run(module, expected=NEGATIVE_CONFIGS[module])
        for expected, guard, fault in MUTATIONS.get(module, []):
            run(module, expected=expected, mutation=(guard, fault))


if __name__ == "__main__":
    main()
