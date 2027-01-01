import hashlib
import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('checkpoint_compare', Path(__file__).with_name('compare_checkpoint_logits.py'))
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class ComparisonAcceptance(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='nxrt-comparator-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.ref = self.root / 'ref'; self.ref.mkdir()
        self.prefix = self.root / 'native'
        self.stdout = self.root / 'stdout'
        raw = struct.pack('<6f', 0., 1., -2., 3., 0., -1.)
        (self.ref / 'logits.f32').write_bytes(raw)
        self.reference = {'outputs': {'shape': [2, 3], 'dtype': 'float32', 'raw_endian': 'little', 'logits_raw_sha256': hashlib.sha256(raw).hexdigest()}, 'steps': [{'consumed_ids': [1, 2], 'queried_logit_position': 1, 'argmax': 1}, {'consumed_ids': [2], 'queried_logit_position': 2, 'argmax': 0}]}
        self.native = {'scope': 'native_cpu_actual_checkpoint_forward', 'consumed_ids': [[1, 2], [2]], 'prompt_ids': [1, 2], 'teacher_forced_id': 2, 'provider': 'native_cpu', 'context_lengths': [2, 3], 'queried_logit_positions': [1, 2], 'dtype': 'little_endian_f32', 'logits_widths': [3, 3], 'greedy_ids': [1, 0]}
        self.row(0).write_bytes(raw[:12]); self.row(1).write_bytes(raw[12:])
        self.publish()

    def row(self, index):
        return Path(f'{self.prefix}.step{index}.f32')

    def publish(self):
        (self.ref / 'receipt.json').write_text(json.dumps(self.reference))
        self.stdout.write_text(json.dumps(self.native) + '\n')

    def run_comparison(self):
        self.publish()
        return compare.run(self.ref, self.prefix, self.stdout, 0.0002, 0.0002)

    def test_equal_complete_rows(self):
        self.assertTrue(self.run_comparison()['status'].startswith('passed'))

    def test_plugin_claims_and_ambiguous_receipts(self):
        self.native.update(requested_plugin="sample", compiled_plugin_partitions=2)
        with self.assertRaisesRegex(ValueError, "placement"):
            self.run_comparison()
        self.native["scope"] = "native_plugin_actual_checkpoint_forward"
        self.native.update(gguf_kv_storage="float16", gguf_packed_activation_preference="float32")
        result = self.run_comparison()
        self.assertEqual(result["gguf_kv_storage"], "float16")
        self.assertEqual(result["gguf_packed_activation_preference"], "float32")
        self.assertEqual(result["requested_plugin"], "sample")
        self.assertEqual(result["compiled_plugin_partitions"], 2)
        with self.stdout.open("a") as output:
            output.write(json.dumps({"scope": "native_hybrid_expert_actual_checkpoint_forward"}))
        with self.assertRaisesRegex(ValueError, "exactly one"):
            compare.native_receipt(self.stdout)
        for name, count in [("", 2), ("sample", 0), ("sample", True), ("sample", -1)]:
            self.native.update(requested_plugin=name, compiled_plugin_partitions=count)
            with self.assertRaises(ValueError):
                self.run_comparison()

    def test_benchmark_requires_claims_and_identical_teacher_forced_history(self):
        policy = {"provider": "native", "placement": "plugin", "requested_plugin": "sample",
                  "context_ceiling": 16, "gguf_kv_storage": "float32",
                  "gguf_packed_activation_preference": "float32"}
        plan = {**policy, "scope": "actual_compiled_native_graph_before_forward",
                "load_wall_s": 1.0, "benchmark": [1, 1, 1], "planned_prompt_ids": [1, 2], "planned_prompt_len": 2,
                "planned_teacher_forced_id": 2, "plugin_partitions": [{"nodes": [{"op": "Add"}]}]}
        load = {**policy, "phase": "load", "compiled_plugin_partitions": 1, "prompt_ids": [1, 2],
                "prompt_len": 2, "greedy_feedback": False, "warmups": 1, "runs": 1, "decode_steps": 1,
                "wall_s": 1.0}
        events = [load]
        for run in range(2):
            for step in range(2):
                path = Path(f"{self.prefix}.run{run}.step{step}.f32")
                path.write_bytes(self.row(step).read_bytes())
                events.append({"phase": ("prefill", "decode")[step], "run": run, "step": step,
                               "warmup": run == 0, "vocab": 3, "input_tokens": 2 - step,
                               "past": 2 + step, "input_id": 2 if step else None,
                               "logits": str(path), "greedy": 1 - step,
                               "wall_s": 3.0 if run == 0 else 0.001})

        def check():
            self.prefix.with_suffix(".plan.json").write_text(json.dumps(plan))
            self.stdout.write_text("\n".join(map(json.dumps, events)))
            return compare.run(self.ref, self.prefix, self.stdout, 0.0002, 0.0002, "sample")

        self.assertEqual(check()["median_ms"], {"prefill": 1.0, "decode": 1.0})
        for record, key, value in [(load, "compiled_plugin_partitions", 0),
                                   (plan, "plugin_partitions", [{"nodes": []}]),
                                   (plan, "gguf_kv_storage", "float16"),
                                   (events[-1], "input_id", 1), (events[1], "warmup", False),
                                   (events[-1], "logits", events[2]["logits"])]:
            with self.subTest(key=key):
                previous = record[key]
                record[key] = value
                with self.assertRaises(ValueError):
                    check()
                record[key] = previous
        # A wrong nonwinning logit in the warmup invalidates the timing.
        Path(events[1]["logits"]).write_bytes(struct.pack("<3f", 0.1, 1., -2.))
        result = check()
        self.assertIsNone(result["median_ms"])
        self.assertEqual([r["failed_values"] for r in result["rows"]], [1, 0, 0, 0])

    def test_discrepancy_counts_actual_failed_value(self):
        self.row(0).write_bytes(struct.pack('<3f', 0.1, 1., -2.))
        result = self.run_comparison()
        self.assertTrue(result['status'].startswith('failed'))
        self.assertEqual(result['rows'][0]['failed_values'], 1)

    def test_nonfinite_and_truncated_rows_refused(self):
        for raw in [struct.pack('<3f', 0., float('nan'), -2.), b'\0' * 11]:
            with self.subTest(raw=raw):
                self.row(0).write_bytes(raw)
                with self.assertRaises(ValueError): self.run_comparison()

    def test_different_history_or_cache_position_refused(self):
        self.native['queried_logit_positions'] = [0, 2]
        with self.assertRaisesRegex(ValueError, 'histories/cache lengths/queried positions'): self.run_comparison()

    def test_declared_argmax_not_trusted(self):
        self.native['greedy_ids'] = [0, 0]
        with self.assertRaisesRegex(ValueError, 'greedy IDs'): self.run_comparison()

    def test_reference_bytes_bound_to_receipt(self):
        (self.ref / 'logits.f32').write_bytes(struct.pack('<6f', 0.1, 1., -2., 3., 0., -1.))
        with self.assertRaisesRegex(ValueError, 'independent reference receipt'): self.run_comparison()


if __name__ == '__main__':
    unittest.main(verbosity=2)
