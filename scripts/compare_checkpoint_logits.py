"""Compare complete same-prefix Native probe rows with an independent F32 reference.

This checks numerical rows and histories; source/model/build provenance is separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from array import array
from pathlib import Path


def read_bounded(path, maximum):
    path = Path(path)
    with path.open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError(f"{path}: input exceeds bounded diagnostic extent {maximum} bytes")
    return data, hashlib.sha256(data).hexdigest()


def read_f32(path, count):
    path = Path(path)
    if count < 1 or count * 4 > 64 * 1024**2:
        raise ValueError(f"{path}: complete row admission requires 1..64MiB of F32 values")
    data, digest = read_bounded(path, count * 4)
    if len(data) != count * 4:
        raise ValueError(f"{path}: expected exactly {count} little-endian F32 values ({count * 4} bytes), got {len(data)} bytes")
    values = array("f")
    if values.itemsize != 4:
        raise ValueError("this Python array('f') does not implement 32-bit floats")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{path}: nonfinite checkpoint logits cannot establish numerical agreement")
    return values, digest


def compare_row(reference, candidate, atol, rtol):
    if len(reference) != len(candidate) or not reference:
        raise ValueError("complete nonempty reference and candidate rows must have equal lengths")
    if not all(math.isfinite(x) for values in (reference, candidate) for x in values):
        raise ValueError("nonfinite logits cannot establish numerical agreement")
    largest = 0.0
    maximum_scaled = 0.0
    sum_squared = 0.0
    failed = 0
    first_failed = None
    for i, (expected, actual) in enumerate(zip(reference, candidate, strict=True)):
        error = abs(actual - expected)
        allowed = atol + rtol * abs(expected)
        largest = max(largest, error)
        maximum_scaled = max(maximum_scaled, error / allowed)
        sum_squared += error * error
        if error > allowed:
            failed += 1
            if first_failed is None:
                first_failed = {"index": i, "reference": expected, "candidate": actual, "absolute_error": error, "allowed": allowed}
    return {"values": len(reference), "maximum_absolute_error": largest, "maximum_error_over_allowed": maximum_scaled, "rms_error": math.sqrt(sum_squared / len(reference)), "failed_values": failed, "first_failed": first_failed, "reference_argmax": max(range(len(reference)), key=reference.__getitem__), "candidate_argmax": max(range(len(candidate)), key=candidate.__getitem__)}


def native_receipt(path):
    data, digest = read_bounded(path, 64 * 1024**2)
    records = []
    for line in data.decode("utf-8").splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and str(value.get("scope", "")).endswith("_actual_checkpoint_forward"):
            records.append(value)
    if len(records) != 1:
        raise ValueError(f"{path}: require exactly one completed actual Native probe receipt; found {len(records)}")
    record = records[0]
    plugin = record.get("requested_plugin")
    count = record.get("compiled_plugin_partitions", 0)
    if type(count) is not int or count < 0:
        raise ValueError("invalid compiled plugin partition count")
    if record["scope"] == "native_plugin_actual_checkpoint_forward":
        if not isinstance(plugin, str) or not plugin.strip() or not count:
            raise ValueError("plugin comparison requires a requested provider and compiled partitions")
    elif record["scope"] != "native_cpu_actual_checkpoint_forward" or plugin is not None or count:
        raise ValueError("unsupported or inconsistent Native checkpoint placement")
    return record, digest


def benchmark_plugin(prefix, stdout, plugin, declaration, expected, atol, rtol):
    """Qualify every warmup and measured row, including placement and history."""
    from statistics import median

    raw, stdout_hash = read_bounded(stdout, 64 * 1024**2)
    events = [json.loads(line) for line in raw.splitlines() if line.lstrip().startswith(b"{")]
    if not events or events[0].get("phase") != "load":
        raise ValueError("expected one Native benchmark load followed by prefill and decode events")
    load, *steps = events
    plan_bytes, plan_hash = read_bounded(prefix.with_suffix(".plan.json"), 128 * 1024**2)
    plan = json.loads(plan_bytes)
    partitions = plan["plugin_partitions"]
    count = load.get("compiled_plugin_partitions")
    if (not plugin.strip() or load.get("requested_plugin") != plugin
            or plan.get("requested_plugin") != plugin or not load["provider"].startswith("native")
            or type(count) is not int or not count or not isinstance(partitions, list)
            or count != len(partitions) or any(not p.get("nodes") for p in partitions)):
        raise ValueError("requested plugin and nonempty compiled partition claims must agree with the plan")
    warm, runs = load["warmups"], load["runs"]
    if (type(warm) is not int or type(runs) is not int or warm < 0 or runs < 1
            or load["decode_steps"] != 1 or len(steps) != 2 * (warm + runs)
            or type(load["wall_s"]) not in (float, int) or not math.isfinite(load["wall_s"])
            or load["wall_s"] <= 0 or load["wall_s"] != plan["load_wall_s"]
            or plan["benchmark"] != [warm, runs, 1] or load["greedy_feedback"] is not False):
        raise ValueError("use --benchmark WARMUPS RUNS 1 with a single explicit prompt and teacher forcing")
    prompt = declaration["steps"][0]["consumed_ids"]
    width = declaration["outputs"]["shape"][1]
    if (plan["scope"] != "actual_compiled_native_graph_before_forward"
            or any(plan[k] != load[k] for k in ("provider", "placement", "context_ceiling"))
            or any(record[k] != "float32" for record in (load, plan)
                   for k in ("gguf_kv_storage", "gguf_packed_activation_preference"))
            or plan["planned_prompt_ids"] != prompt or load["prompt_ids"] != prompt
            or load["prompt_len"] != len(prompt) or plan["planned_prompt_len"] != len(prompt)
            or load["context_ceiling"] < len(prompt) + 1 or plan["planned_teacher_forced_id"] != prompt[-1]):
        raise ValueError("benchmark plan must match the explicit reference prompt and both FP32 policies")
    results = []
    for index, event in enumerate(steps):
        run_id, row = divmod(index, 2)
        phase = ("prefill", "decode")[row]
        path = Path(f"{prefix}.run{run_id}.step{row}.f32")
        wall = event["wall_s"]
        if (event["phase"] != phase or event["run"] != run_id or event["step"] != row
                or event["warmup"] is not (run_id < warm) or event["vocab"] != width
                or event["input_tokens"] != (1 if row else len(prompt))
                or event["past"] != len(prompt) + row or event["input_id"] != (prompt[-1] if row else None)
                or Path(event["logits"]).resolve() != path.resolve()
                or type(wall) not in (float, int) or not math.isfinite(wall) or wall <= 0):
            raise ValueError(f"unexpected run, history, file or duration at run {run_id} {phase}")
        values, digest = read_f32(path, width)
        result = compare_row(expected[row * width:(row + 1) * width], values, atol, rtol)
        if (result["candidate_argmax"] != event["greedy"]
                or result["reference_argmax"] != declaration["steps"][row]["argmax"]):
            raise ValueError(f"declared greedy IDs disagree with row bytes at run {run_id} {phase}")
        result.update(run=run_id, row=row, warmup=event["warmup"], wall_s=wall, native_sha256=digest)
        results.append(result)
    passed = all(r["failed_values"] == 0 and r["reference_argmax"] == r["candidate_argmax"] for r in results)
    return {
        "native_scope": "native_plugin_benchmark",
        "requested_plugin": plugin, "compiled_plugin_partitions": count,
        "gguf_kv_storage": plan["gguf_kv_storage"],
        "gguf_packed_activation_preference": plan["gguf_packed_activation_preference"],
        "claimed_nodes": sum(len(p["nodes"]) for p in partitions),
        "native_plan_sha256": plan_hash, "native_stdout_sha256": stdout_hash,
        "status": "passed complete plugin benchmark comparison" if passed else "failed plugin benchmark comparison",
        "scope": "Two-step FP32 arithmetic preference and KV policy. Claims do not establish device-only execution.",
        "load_s": load["wall_s"], "warmups": warm, "runs": runs, "rows": results,
        "median_ms": {
            phase: 1000 * median(r["wall_s"] for r in results if not r["warmup"] and r["row"] == i)
            for i, phase in enumerate(("prefill", "decode"))
        } if passed else None,
    }


def run(reference_dir, native_prefix, native_stdout, atol, rtol, benchmark=None):
    reference_dir, native_prefix = Path(reference_dir), Path(native_prefix)
    receipt_bytes, receipt_digest = read_bounded(reference_dir / "receipt.json", 2 * 1024**2)
    declaration = json.loads(receipt_bytes)
    rows, width = declaration["outputs"]["shape"]
    if type(rows) is not int or type(width) is not int or rows != 2 or rows != len(declaration["steps"]) or width < 1:
        raise ValueError("reference must contain two complete vocabulary rows")
    histories = [step["consumed_ids"] for step in declaration["steps"]]
    if any(not isinstance(ids, list) or not ids or any(type(token) is not int or not 0 <= token <= 0xffffffff for token in ids) for ids in histories):
        raise ValueError("reference histories must contain actual nonempty uint32 token-ID arrays")
    if histories[1] != [histories[0][-1]]:
        raise ValueError("reference requires teacher forcing with the last prompt token")
    lengths = [len(histories[0]), len(histories[0]) + 1]
    queried_positions = [length - 1 for length in lengths]
    if [step["queried_logit_position"] for step in declaration["steps"]] != queried_positions:
        raise ValueError("reference histories/cache lengths/queried positions differ")
    if declaration["outputs"]["dtype"] != "float32" or declaration["outputs"]["raw_endian"] != "little":
        raise ValueError("reference must contain little-endian F32 values")
    expected, reference_digest = read_f32(reference_dir / "logits.f32", rows * width)
    if reference_digest != declaration["outputs"]["logits_raw_sha256"]:
        raise ValueError(f"{reference_dir}/logits.f32: bytes differ from the independent reference receipt")
    if benchmark is not None:
        report = benchmark_plugin(native_prefix, native_stdout, benchmark, declaration, expected, atol, rtol)
        report.update(reference_receipt_sha256=receipt_digest, reference_raw_sha256=reference_digest,
                      atol=atol, rtol=rtol, consumed_ids=histories, context_lengths=lengths)
        return report

    native, stdout_digest = native_receipt(native_stdout)
    if native["prompt_ids"] != histories[0] or native["teacher_forced_id"] != histories[0][-1] or not native["provider"].startswith("native"):
        raise ValueError("require the two-step Native prompt/explicit teacher-forcing contract")
    if native["consumed_ids"] != histories or native["context_lengths"] != lengths or native["queried_logit_positions"] != queried_positions:
        raise ValueError("reference and Native consumed histories/cache lengths/queried positions differ; comparing different histories is invalid")
    if native["dtype"] != "little_endian_f32" or native["logits_widths"] != [width] * rows:
        raise ValueError("reference and Native complete F32 vocabulary row declarations disagree")
    results = []
    for row in range(rows):
        path = Path(f"{native_prefix}.step{row}.f32")
        candidate, candidate_digest = read_f32(path, width)
        result = compare_row(expected[row * width:(row + 1) * width], candidate, atol, rtol)
        if result["reference_argmax"] != declaration["steps"][row]["argmax"] or result["candidate_argmax"] != native["greedy_ids"][row]:
            raise ValueError("declared greedy IDs disagree with complete row bytes")
        result.update(row=row, native_file=str(path), native_sha256=candidate_digest)
        results.append(result)
    return {"native_scope": native["scope"], "requested_plugin": native.get("requested_plugin"),
            "compiled_plugin_partitions": native.get("compiled_plugin_partitions"),
            "gguf_kv_storage": native.get("gguf_kv_storage"),
            "gguf_packed_activation_preference": native.get("gguf_packed_activation_preference"),
            "status": "passed complete same-history F32 row comparison" if all(row["failed_values"] == 0 for row in results) else "failed complete F32 row comparison", "scope": "Numerical/history checks only; model/source/build identity must be established separately", "atol": atol, "rtol": rtol, "reference_receipt_sha256": receipt_digest, "reference_raw_sha256": reference_digest, "native_stdout_sha256": stdout_digest, "consumed_ids": histories, "context_lengths": lengths, "rows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--native-prefix", type=Path, required=True)
    parser.add_argument("--native-stdout", type=Path, required=True)
    parser.add_argument("--benchmark-plugin", metavar="PROVIDER",
                        help="check a two-step plugin benchmark with explicit FP32 activation and KV policies")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--rtol", type=float, default=2e-4)
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.atol, args.rtol)):
        parser.error("--atol and --rtol must be finite positive values")
    result = run(args.reference_dir, args.native_prefix, args.native_stdout, args.atol, args.rtol, args.benchmark_plugin)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"].startswith("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
