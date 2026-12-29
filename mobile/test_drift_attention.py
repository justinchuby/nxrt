"""Exercise the trace contract without requiring either optional plugin."""

import runpy
import unittest
from pathlib import Path

summarize = runpy.run_path(str(Path(__file__).with_name("check-drift-attention.py")))["summarize"]


class TraceTests(unittest.TestCase):
    def test_gles_order_and_padding(self):
        lines = [
            f"INSTRUMENTATION_STATUS: round{i}=drift-attention-append past={3 + 2 * i} capacity=128 "
            "host_input_bytes=2632 host_output_bytes=2112 run_ms=2.04"
            for i in (1, 2, 0)
        ]
        lines += ["INSTRUMENTATION_STATUS: nxrtAttentionVerified=opengl_es", "OK (1 test)"]
        result = list(summarize(lines, "opengl_es"))
        self.assertIn("past=3 logicalInput=112", result[0])
        self.assertIn("hostOutput=2112", result[2])
        for broken in (lines[1:], lines[:-1], lines + lines[:1], [lines[0].replace("2632", "112"), *lines[1:]]):
            with self.assertRaises(ValueError):
                list(summarize(broken, "opengl_es"))

    def test_metal_needs_both_execution_and_validation(self):
        lines = []
        for size in (112, 144, 176):
            lines += [
                "drift-metal submissions=1 graph_nodes=13 repacked_bytes=64",
                f"drift-graph-run inputs=5 outputs=3 host_upload_bytes=0 host_download_bytes={size} "
                "direct_output_bytes=0 reused_kv_bytes=0",
            ]
        lines += ["nxrtAttentionVerified=metal", "** TEST SUCCEEDED **"]
        self.assertEqual(len(list(summarize(lines, "metal"))), 3)
        for index in range(len(lines)):
            with self.assertRaises(ValueError):
                list(summarize(lines[:index] + lines[index + 1:], "metal"))
        for broken in (lines[0].replace("submissions=1", "submissions=0"), lines[0].replace("nodes=13", "nodes=0")):
            with self.assertRaises(ValueError):
                list(summarize([broken, *lines[1:]], "metal"))


if __name__ == "__main__":
    unittest.main()
