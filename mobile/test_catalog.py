"""Check the bundled catalog inventory without compiling workflow documents."""
import json
from pathlib import Path
import unittest

CATALOG = Path(__file__).parent / "catalog"


class Catalog(unittest.TestCase):
    def assert_stage_bindings(self, stage, peer):
        program = stage["programs"][stage["default"]]
        for side in ("inputs", "outputs"):
            contracts = {key: value["contract"] for key, value in peer[side].items()}
            self.assertEqual(program[side], contracts)
        invoke, *emits = peer["steps"]
        self.assertEqual(invoke["kind"], "invoke")
        self.assertEqual(program["body"][0]["invoke"],
                         {key: invoke[key] for key in ("component", "inputs", "outputs")})
        self.assertEqual(peer["publication_mode"], "commit_only")
        for step in emits:
            self.assertEqual((step["kind"], step["mode"]), ("emit", "replace"))
        self.assertEqual(program["body"][1:], [
            {"emit": {"value": step["value"], "output": step["output"]}} for step in emits
        ])

    def test_transducer_programs(self):
        root = CATALOG / "workflows"
        doc = json.loads((root / "starlingEncoder/transducer.json").read_text())
        view = doc["interfaces"]["transducer"]
        self.assertEqual(view["contract"], "pkg.nxrt.speech.transducer@1")
        roles = view["programs"]
        self.assertEqual(set(roles), {"encode", "predict", "join"})
        profile = view["parameters"]
        programs = doc["programs"]
        pins = [json.loads(p) for p in json.loads((CATALOG / "starling.json").read_text())]
        for index, (role, name) in enumerate(zip(
            ("encode", "predict", "join"), ("starlingEncoder", "starlingDecoder", "starlingJoiner")
        )):
            stage = json.loads((root / name / "inference_metadata.json").read_text())
            expected = stage["programs"][stage["default"]]
            artifact = doc["components"][name]["graph"]
            self.assertEqual(artifact.split(".")[0], Path(pins[index]["filename"]).name.split("-")[0].split(".")[0])
            program = programs[roles[role]]
            if role != "encode":
                self.assertEqual(program, expected)
                continue
            features, *body = program["body"]
            expected["body"][0]["invoke"]["inputs"]["x"] = features["invoke"]["outputs"]["x"]
            self.assertEqual(body, expected["body"])
            self.assertEqual(program["inputs"].keys() - {profile["pcm"]},
                             program["outputs"].keys() - {profile["frames"]})
            for key in expected["inputs"].keys() - {"x"}:
                for side in ("inputs", "outputs"):
                    self.assertEqual(program[side][key], expected[side][key])
        scores = programs[roles["join"]]["outputs"][profile["scores"]]
        self.assertEqual(scores["shape"], [1, profile["classes"]])

    def test_ctc_pipeline(self):
        doc = json.loads((CATALOG / "workflows/nemo/ctc.json").read_text())
        view = doc["interfaces"]["ctc"]
        self.assertEqual(view["contract"], "pkg.nxrt.speech.ctc@1")
        config = view["parameters"]
        workflow = doc["programs"][view["program"]]
        frontend, acoustic, emit = workflow["body"]
        self.assertEqual(frontend["invoke"]["outputs"], acoustic["invoke"]["inputs"])
        self.assertEqual(emit["emit"]["output"], config["logits"])
        tokens = (CATALOG / "nemo_tokens.txt").read_text().splitlines()
        self.assertEqual(len(tokens), config["classes"])
        self.assertEqual(tokens[config["blank_id"]].split()[0], "<blk>")
        self.assertEqual(workflow["outputs"][config["logits"]]["shape"][-1], len(tokens))

    def test_paired_programs_match_pinned_graphs(self):
        root = CATALOG / "workflows"
        doc = json.loads((root / "nanoFeatures/paired.json").read_text())
        pins = [json.loads(p) for p in json.loads((CATALOG / "cohere.json").read_text())]
        profile = doc["extensions"]["pkg.nxrt.speech.encoder_decoder"]["config"]
        pipeline = doc["pipeline"]
        encoder = pipeline["workflow"]
        decoder = pipeline["additional_workflows"][profile["decode_program"]]
        self.assertEqual(set(encoder["components"]), {"nanoEncoder", "nanoDecoder"})
        for name, index in [("nanoEncoder", 0), ("nanoDecoder", 2)]:
            component = encoder["components"][name]
            self.assertEqual(component, {"implementation": {
                "kind": "onnx", "artifact": Path(pins[index]["filename"]).name,
            }})
        stage = json.loads((root / "nanoEncoder/inference_metadata.json").read_text())
        self.assert_stage_bindings(stage, encoder)
        stage = json.loads((root / "nanoDecoder/inference_metadata.json").read_text())
        self.assert_stage_bindings(stage, decoder)
        self.assertFalse(decoder["components"])
        feedback = stage["interfaces"]["feedback"]["parameters"]["bindings"]
        for name, axis in profile["epoch"]["feedback"].items():
            self.assertEqual(feedback[name]["initial"], "zeros")
            self.assertEqual(feedback[name]["hints"]["recurrence"]["axis"], axis)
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
            if doc["schema_version"] == "v3":
                program = doc["programs"][doc["default"]]
                components = {key: value["graph"] for key, value in doc["components"].items()}
                inputs, outputs = program["inputs"], program["outputs"]
                for view in doc.get("interfaces", {}).values():
                    if view.get("contract") == "pkg.nxrt.text.generate@1":
                        params = view["parameters"]
                        logits = doc["programs"][view["program"]]["outputs"][params["logits"]]
                        self.assertEqual(params["vocab_size"], logits["shape"][-1], name)
            else:
                self.assertEqual(doc["schema_version"], "v2")
                workflow = doc["pipeline"]["workflow"]
                components = {key: value["implementation"]["artifact"]
                              for key, value in workflow["components"].items()}
                inputs = {key: port["contract"] for key, port in workflow["inputs"].items()}
                outputs = {key: port["contract"] for key, port in workflow["outputs"].items()}
                if "tokenizer" in doc.get("package", {}):
                    vocab = doc["package"]["tokenizer"]["vocab_size"]
                    self.assertEqual(vocab, outputs["logits"]["shape"][-1], name)
            bundled = path.with_name("input.onnx.textproto")
            if bundled.exists():
                self.assertEqual(components.pop("normalize"), bundled.name)
            actual[name], = components.values()
            for key in inputs.keys() & outputs.keys():
                source, target = inputs[key], outputs[key]
                self.assertEqual(source["dtype"], target["dtype"], (name, key))
                self.assertEqual(len(source["shape"]), len(target["shape"]), (name, key))
        self.assertEqual(stages, actual)


if __name__ == "__main__":
    unittest.main()
