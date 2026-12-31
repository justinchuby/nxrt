#!/usr/bin/env bash
# Run from the workspace with the scoped SDK installed. Each session test owns
# its process-wide MLX settings and starts with a fresh trace.
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]]; then
  echo "The MLX GPU tests require Apple Silicon macOS." >&2
  exit 1
fi
: "${MLX_PREFIX:?Set MLX_PREFIX to the absolute path of the scoped MLX SDK}"
unset ONNXRUNTIME_EP_MLX_NO_COMPILE ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE ONNXRUNTIME_EP_MLX_TRACE
artifact="$(cargo build --locked -p nxrt-ep-mlx --message-format=json-render-diagnostics |
  python3 -c '
import json, sys
[plugin] = [f for event in map(json.loads, sys.stdin)
            if event.get("reason") == "compiler-artifact"
            and event["target"]["name"] == "nxrt_ep_mlx"
            for f in event["filenames"] if f.endswith(".dylib")]
print(plugin)')"
export NXRT_MLX_PLUGIN_PATH="$artifact"
artifact_dir="$(dirname "$artifact")"
traces="$(mktemp -d "$artifact_dir/mlx-tests.XXXXXX")"
echo "MLX traces in $traces"
ONNXRUNTIME_EP_MLX_TRACE="$traces/strict.json" cargo test --locked -p nxrt-ep-mlx --test strict_session -- --ignored --test-threads=1

python3 - "$traces/strict.json" <<'TRACE'
import json
import sys

with open(sys.argv[1]) as f:
    events = json.load(f)
cross = [e["args"]["cache"] for e in events if e["name"] == "mlx.compute[decode]"
         and e["args"]["ops"] == "MultiHeadAttention,MultiHeadAttention"]
if cross != ["MISS", "HIT", "HIT", "HIT"]:
    sys.exit(f"Expected compiled cross-attention and three warm replays, got {cross}")
plans = [e["args"] for e in events if e["name"] == "mlx.compute[general]"]
converted = [plan for plan in plans if plan["ops"] == "Add,Swish,Unsqueeze"]
if len(converted) != 2:
    sys.exit(f"Expected two MLX runs with fused Swish, got {plans}")
expanded = [e["args"] for e in events if e["name"] == "Unsqueeze" and "inputs" in e["args"]]
if len(expanded) != 1 or expanded[0]["opset"] != 29 or expanded[0]["inputs"] != 2:
    sys.exit(f"Expected opset 11 axes attribute converted to an input, got {expanded}")
plans = [plan for plan in plans if plan["ops"] == "MatMul,Relu"]
if len(plans) != 5:
    sys.exit(f"Expected one compiled MatMul + Relu partition on each invocation, got {plans}")
if any(plans[i]["cache"] != "HIT" for i in (2, 4)):
    sys.exit(f"Repeated shapes did not reuse their MLX plans, got {plans}")
if not any(e["name"] == "mlx.eval" for e in events):
    sys.exit("Missing MLX evaluation in strict session trace")
TRACE

session_test() {
  local case_name="$1"
  ONNXRUNTIME_EP_MLX_TRACE="$traces/$case_name.json" \
    cargo test --locked -p nxrt-session --lib "$case_name" -- --exact --ignored --test-threads=1 | tee "$traces/$case_name.log"
  grep -Fq 'test result: ok. 1 passed' "$traces/$case_name.log"
}
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test state::feedback::resident::tests::mlx_opaque_whole_program_keeps_host_io_explicit
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test hetero::tests::mlx_governed_device_cuts_survive_pressure_and_session_teardown
scoped_case=hetero::tests::region_resources_tests::mlx_shared_workspace_funds_whole_and_mixed_device_regions
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test "$scoped_case"
python3 - "$traces/$scoped_case.json" <<'TRACE'
import collections
import json
import sys

with open(sys.argv[1]) as trace:
    events = json.load(trace)
# Three whole MLX programs and two Device/Host/Device programs stay live
# together. The CPU-only winner and a rejected assignment need no MLX Compile.
compiled = sum(e["name"] == "mlx.compile" for e in events)
runs = collections.defaultdict(list)
for event in events:
    if event["name"] == "mlx.compute[general]":
        args = event["args"]
        runs[args["partition_id"], args["ops"]].append(args["cache"])
plans = collections.Counter(ops for _, ops in runs)
if compiled != 7 or plans != {"Neg,Relu,Neg": 3, "Neg": 4}:
    sys.exit(f"Expected compilation of only the seven selected MLX regions, got {compiled} compiles and {plans}")
if any(history != ["MISS", "HIT", "HIT"] for history in runs.values()):
    sys.exit(f"Expected two warm hits per scoped MLX region, got {dict(runs)}")
TRACE
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test state::feedback::resident::tests::mlx_resident_history_without_intermediate_readback
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test state::feedback::resident::tests::growth::mlx_resident_restart_with_no_spare_host_payload
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test state::feedback::resident::tests::growth::moves::mlx_resident_shrink_strided_profiles
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test state::feedback::resident::tests::growth::moves::mlx_resident_first_device_standby
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test state::feedback::resident::tests::growth::moves::mlx_resident_writer_round_trip
ONNXRUNTIME_EP_MLX_DEVICE_TENSORS=1 session_test state::feedback::resident::tests::growth::moves::mlx_resident_growth_on_both_writer_moves
session_test hetero::tests::mlx_fixed_cut_keeps_data_dependent_host_intermediate_private
session_test mlx_controlflow_semantic_tests::mlx_converts_nested_unsqueeze_before_claim
session_test mlx_controlflow_semantic_tests::mlx_if_lexical_capture_uses_current_condition_and_inputs_a_b_a
session_test mlx_controlflow_semantic_tests::mlx_loop_current_carried_values_survive_more_than_sixteen_host_specializations
session_test mlx_controlflow_semantic_tests::mlx_unselected_rng_branch_and_zero_trip_rng_body_refuse_semantic_inventory
session_test mlx_input_backing_tests::mlx_scatter_positions_require_the_exact_compiled_writer
session_test mlx_input_backing_tests::mlx_retained_kv_tail_uses_exact_compiled_rows
ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE=1 session_test mlx_input_backing_tests::mlx_fixed_scatter_copies_only_one_aliased_row
ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE=1 session_test mlx_input_backing_tests::mlx_linear_tensor_scatter_publishes_only_the_aliased_interval
ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE=1 session_test mlx_input_backing_tests::mlx_mixed_tensor_scatter_reuses_bound_state
session_test mlx_input_backing_tests::mlx_mixed_session_imports_warmed_cpu_boundary
session_test mlx_input_backing_tests::mlx_routed_verify_interleaves_scoped_host_boundaries
session_test mlx_input_backing_tests::mlx_scoped_mixed_session_imports_warmed_cpu_boundary
session_test mlx_input_backing_tests::mlx_compiled_session_registered_input_retains_original_funding_and_reads_mutations
ONNXRUNTIME_EP_MLX_NO_GENERAL_COMPILE=1 session_test mlx_input_backing_tests::mlx_eager_session_registered_input_retains_original_funding_and_reads_mutations

# The outer partition can remain eager while the packed region is compiled.
ONNXRUNTIME_EP_MLX_TRACE="$traces/packed_moe.json" \
  cargo test --locked -p nxrt-executor --lib selected::native_graph_tests::mlx_whole_packed_moe_recovers_capture_after_prefill \
    -- --exact --ignored --test-threads=1 | tee "$traces/packed_moe.log"
grep -Fq 'test result: ok. 1 passed' "$traces/packed_moe.log"
python3 - "$traces/packed_moe.json" <<'TRACE'
import json
import sys

with open(sys.argv[1]) as trace:
    regions = [e for e in json.load(trace) if e["name"].startswith("mlx.region[") and e["args"].get("packed_nodes")]
# Rows 3, 3, 5, 3, 5, 3. Both grouped products must stay together and reuse each shape.
expected = ["MISS", "HIT", "RETRACE", "HIT", "HIT", "HIT"]
if ([e["args"]["cache"] for e in regions] != expected
        or len({(e["args"]["partition_id"], e["args"]["region_id"]) for e in regions}) != 1
        or any(e["name"] != "mlx.region[general]" or e["args"]["packed_nodes"] != 2 for e in regions)):
    sys.exit(f"Expected one compiled packed MoE region with two shape specializations, got {regions}")
TRACE

cargo test --locked -p nxrt-ep-mlx --lib -- --test-threads=1
