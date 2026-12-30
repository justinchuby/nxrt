import json
import unittest

from catalog_bindings import ROOT, compile_stage


class CatalogBindings(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((ROOT / "catalog/workflows/tiny/inference_metadata.json").read_text())
        self.workflow = self.doc["pipeline"]["workflow"]

    def test_graph_rename_keeps_carry(self):
        ports = self.workflow["steps"][0]["outputs"]
        ports["updated"] = ports.pop("present.0.key")
        _, _, outputs, _ = compile_stage(self.doc, "tiny")
        self.assertEqual(dict((key, graph) for key, graph, *_ in outputs)["cache0"], "updated")

    def test_unsupported_control_flow_fails_closed(self):
        self.workflow["steps"][0]["kind"] = "loop"
        with self.assertRaisesRegex(ValueError, "invocation"):
            compile_stage(self.doc, "tiny")

    def test_rejects_incompatible_feedback(self):
        self.workflow["outputs"]["cache0"]["contract"]["dtype"] = "int64"
        with self.assertRaisesRegex(ValueError, "feedback"):
            compile_stage(self.doc, "tiny")

    def test_rejects_inconsistent_vocabulary(self):
        self.doc["package"]["tokenizer"]["vocab_size"] += 1
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            compile_stage(self.doc, "tiny")

    def test_every_pinned_graph_has_a_stage(self):
        catalog = ROOT / "catalog"
        pins = []
        for path in catalog.glob("*.json"):
            if path.stem in {"replay_cases", "tiny_tokenizer", "mnli_tokenizer", "mms_vocab"}:
                continue
            data = json.loads(path.read_text())
            for pin in [json.loads(x) for x in data] if isinstance(data, list) else [data]:
                if pin["filename"].endswith(".onnx"):
                    pins.append(pin["filename"])
        pins.extend(x.name for x in catalog.glob("*.onnx.textproto"))
        declared = [compile_stage(json.loads(p.read_text()), p.parent.name)[0]
                    for p in catalog.glob("workflows/*/inference_metadata.json")]
        self.assertCountEqual(declared, pins)


if __name__ == "__main__":
    unittest.main()
