"""Check the bundled catalog inventory without compiling workflow documents."""
import json
from pathlib import Path
import unittest

CATALOG = Path(__file__).parent / "catalog"


class Catalog(unittest.TestCase):
    def test_all_graphs_have_workflows(self):
        # Multi-file downloads are ordered by their signed descriptors.
        groups = {
            "cohere": ["nanoEncoder", "nanoDecoder"],
            "starling": ["starlingEncoder", "starlingDecoder", "starlingJoiner"],
        }
        stages = {}
        for path in CATALOG.glob("*.json"):
            if path.stem == "replay_cases":
                continue
            doc = json.loads(path.read_text())
            pins = [json.loads(x) for x in doc] if isinstance(doc, list) else [doc]
            graphs = [pin for pin in pins if pin["filename"].endswith(".onnx")]
            if graphs:
                names = groups.get(path.stem, [path.stem])
                self.assertEqual(len(graphs), len(names), path)
                stages.update(dict.fromkeys(names, "model.onnx"))
        features = {
            "mobilenet_input.onnx.textproto": "normalize",
            "cohere_features.onnx.textproto": "nanoFeatures",
            "nemo_features.onnx.textproto": "nemoFeatures",
            "starling_features.onnx.textproto": "starlingFeatures",
        }
        self.assertCountEqual(features, [p.name for p in CATALOG.glob("*.onnx.textproto")])
        stages.update(dict.fromkeys(features.values(), "model.onnx.textproto"))
        actual = {}
        for path in CATALOG.glob("workflows/*/inference_metadata.json"):
            name = path.parent.name
            doc = json.loads(path.read_text())
            workflow = doc["pipeline"]["workflow"]
            component, = workflow["components"].values()
            actual[name] = component["implementation"]["artifact"]
            outputs = workflow["outputs"]
            for key in workflow["inputs"].keys() & outputs.keys():
                source = workflow["inputs"][key]["contract"]
                target = outputs[key]["contract"]
                self.assertEqual(source["dtype"], target["dtype"], (name, key))
                self.assertEqual(len(source["shape"]), len(target["shape"]), (name, key))
            if "tokenizer" in doc.get("package", {}):
                vocab = doc["package"]["tokenizer"]["vocab_size"]
                self.assertEqual(vocab, outputs["logits"]["contract"]["shape"][-1], name)
        self.assertEqual(stages, actual)


if __name__ == "__main__":
    unittest.main()
