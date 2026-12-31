"""Check the bundled catalog inventory without compiling workflow documents."""
import json
from pathlib import Path
import unittest

CATALOG = Path(__file__).parent / "catalog"


class Catalog(unittest.TestCase):
    def test_ctc_pipeline(self):
        doc = json.loads((CATALOG / "workflows/nemo/ctc.json").read_text())
        config = doc["extensions"]["pkg.nxrt.speech.ctc"]["config"]
        workflow = doc["pipeline"]["workflow"]
        frontend, acoustic, emit = workflow["steps"]
        self.assertEqual(frontend["outputs"], acoustic["inputs"])
        self.assertEqual(emit["output"], config["logits"])
        tokens = (CATALOG / "nemo_tokens.txt").read_text().splitlines()
        self.assertEqual(len(tokens), config["classes"])
        self.assertEqual(tokens[config["blank_id"]].split()[0], "<blk>")
        self.assertEqual(workflow["outputs"][config["logits"]]["contract"]["shape"][-1], len(tokens))

    def test_paired_programs_match_pinned_graphs(self):
        root = CATALOG / "workflows"
        doc = json.loads((root / "nanoFeatures/paired.json").read_text())
        pins = [json.loads(p) for p in json.loads((CATALOG / "cohere.json").read_text())]
        profile = doc["extensions"]["pkg.nxrt.speech.encoder_decoder"]["config"]
        pipeline = doc["pipeline"]
        encoder = pipeline["workflow"]
        decoder = pipeline["additional_workflows"][profile["decode_program"]]
        components = {}
        for name, index, program in [("nanoEncoder", 0, encoder), ("nanoDecoder", 2, decoder)]:
            stage = json.loads((root / name / "inference_metadata.json").read_text())
            expected = stage["pipeline"]["workflow"]
            component = expected.pop("components")[name]
            component["implementation"]["artifact"] = Path(pins[index]["filename"]).name
            components[name] = component
            self.assertEqual(expected, {k: v for k, v in program.items() if k != "components"})
        self.assertEqual(encoder["components"], components)
        self.assertFalse(decoder["components"])
        carries = decoder["inputs"].keys() & decoder["outputs"].keys()
        self.assertEqual(carries, profile["epoch"]["feedback"].keys())
        self.assertEqual(doc["package"]["tokenizer"]["vocab_size"],
                         decoder["outputs"]["logits"]["contract"]["shape"][-1])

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
            components = workflow["components"].copy()
            bundled = path.with_name("input.onnx.textproto")
            if bundled.exists():
                self.assertEqual(components.pop("normalize")["implementation"]["artifact"], bundled.name)
            component, = components.values()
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
