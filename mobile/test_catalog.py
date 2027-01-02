"""Check the bundled catalog inventory without compiling workflow documents."""
import hashlib
import json
from pathlib import Path
import unittest
import zipfile

CATALOG = Path(__file__).parent / "catalog"


class Catalog(unittest.TestCase):
    def test_offline_install_pins(self):
        native = CATALOG.parent / "native"
        for fixture in ("external", "chat", "generation", "completion", "dual"):
            with self.subTest(fixture=fixture):
                pin = json.loads((native / f"{fixture}.pin.json").read_bytes())
                data = (native / f"{fixture}.nxrtpackage").read_bytes()
                self.assertEqual(pin["bytes"], len(data))
                self.assertEqual(pin["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(pin["filename"], "nested/model.nxrtpackage")

    def test_generation_without_a_default(self):
        with zipfile.ZipFile(CATALOG.parent / "native" / "dual.nxrtpackage") as archive:
            doc = json.loads(archive.read("inference_metadata.json"))
        self.assertNotIn("default", doc)
        views = doc["interfaces"]
        self.assertEqual(set(views), {"complete", "reply"})
        self.assertEqual(views["complete"]["program"], views["reply"]["program"])
        self.assertNotIn("chat", views["complete"]["parameters"])
        self.assertEqual(views["complete"]["parameters"]["max_rows"], 6)
        self.assertIn("chat", views["reply"]["parameters"])

    def test_workflow_bindings(self):
        for name, suffix, role in [
            ("tiny", "tokenizer", "tokenizer"),
            ("mnli", "tokenizer", "tokenizer"),
            ("mms", "vocab", "vocabulary"),
        ]:
            with self.subTest(name=name):
                root = CATALOG / "workflows" / name
                manifest = json.loads((root / "hub.json").read_text())
                doc = json.loads((root / "inference_metadata.json").read_text())
                graph = json.loads((CATALOG / f"{name}.json").read_text())
                extra = json.loads((CATALOG / f"{name}_{suffix}.json").read_text())
                self.assertEqual(manifest["repository"], graph["repository"])
                self.assertEqual(graph["repository"], extra["repository"])
                self.assertEqual(graph["revision"], extra["revision"])
                self.assertEqual(manifest["samples"], [])
                component, = doc["components"].values()
                for view in doc["interfaces"].values():
                    self.assertEqual(manifest["files"], {
                        component["graph"]: graph["filename"],
                        view["parameters"][role]: extra["filename"],
                    })

    def test_bundled_assets(self):
        workflows = CATALOG / "workflows"
        for document in ["mobilenet/rgb", "nemo/ctc", "starlingEncoder/transducer"]:
            with self.subTest(document=document):
                doc = json.loads((workflows / f"{document}.json").read_text())
                assets = json.loads((workflows / f"{document}.assets.json").read_text())
                required = {item["graph"] for item in doc["components"].values()}
                for view in doc["interfaces"].values():
                    params = view["parameters"]
                    if "tokens" in params:
                        required.add(params["tokens"])
                    if "labels" in params:
                        required.add(params["labels"]["path"])
                hub = (workflows / document).parent / "hub.json"
                downloaded = set(json.loads(hub.read_text())["files"]) if hub.exists() else {"model.onnx"}
                self.assertTrue(downloaded.isdisjoint(assets))
                self.assertEqual(required, downloaded.union(assets))
                for alias, resource in assets.items():
                    for name in (alias, resource):
                        self.assertEqual(Path(name).name, name)
                        self.assertNotIn(name, {"", ".", "..", "inference_metadata.json"})
                    self.assertTrue((CATALOG / resource).is_file(), resource)

    def test_caption_files(self):
        for folder, snapshot in [("starlingEncoder", "starling"), ("nanoFeatures", "cohere")]:
            manifest = json.loads((CATALOG / "workflows" / folder / "hub.json").read_text())
            pins = json.loads((CATALOG / f"{snapshot}.json").read_text())
            paths = list(manifest["files"].values()) + manifest["samples"]
            self.assertCountEqual(paths, [json.loads(pin)["filename"] for pin in pins])
            self.assertEqual(len(set(paths)), len(paths))
            for leaf in manifest["files"]:
                self.assertEqual(Path(leaf).name, leaf)
                self.assertNotIn(leaf, {"", ".", "..", "inference_metadata.json"})

    def test_transducer_programs(self):
        root = CATALOG / "workflows"
        doc = json.loads((root / "starlingEncoder/transducer.json").read_text())
        view = doc["interfaces"]["transducer"]
        self.assertEqual(view["contract"], "pkg.nxrt.speech.transducer@1")
        roles = view["programs"]
        self.assertEqual(set(roles), {"encode", "predict", "join"})
        profile = view["parameters"]
        programs = doc["programs"]
        manifest = json.loads((root / "starlingEncoder/hub.json").read_text())
        files = manifest["files"]
        self.assertEqual(files[profile["tokens"]], "tokens.txt")
        self.assertEqual(manifest["samples"], ["test_wavs/zh.wav", "test_wavs/en.wav", "test_wavs/ja.wav"])
        for role, name in zip(
            ("encode", "predict", "join"), ("starlingEncoder", "starlingDecoder", "starlingJoiner"), strict=True
        ):
            stage = json.loads((root / name / "inference_metadata.json").read_text())
            expected = stage["programs"][stage["default"]]
            artifact = doc["components"][name]["graph"]
            self.assertEqual(artifact.split(".")[0], Path(files[artifact]).name.split("-")[0].split(".")[0])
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
        files = json.loads((root / "nanoFeatures/hub.json").read_text())["files"]
        self.assertEqual(doc["schema_version"], "v3")
        view = doc["interfaces"]["encoder_decoder"]
        self.assertEqual(view["contract"], "pkg.nxrt.speech.encoder_decoder@1")
        profile = view["parameters"]
        captions = doc["interfaces"]["captions"]
        self.assertEqual(captions["contract"], "pkg.nxrt.speech.utterances@1")
        self.assertEqual(captions["programs"], view["programs"])
        self.assertEqual(captions["parameters"]["recognizer"], "encoder_decoder")
        segments = captions["parameters"]["segments"]
        frontend = profile["frontend"]
        self.assertEqual(segments["sample_rate"], frontend["sampling_rate"])
        self.assertLessEqual(segments["maximum_samples"],
                             frontend["sampling_rate"] * frontend["max_audio_clip_s"])
        self.assertEqual(set(doc["components"]), {"nanoEncoder", "nanoDecoder"})
        for name, role in [("nanoEncoder", "encode"), ("nanoDecoder", "decode")]:
            graph = doc["components"][name]["graph"]
            self.assertEqual(files[graph], f"onnx/{graph}")
            self.assertEqual(files[graph + "_data"], f"onnx/{graph}_data")
            stage = json.loads((root / name / "inference_metadata.json").read_text())
            self.assertEqual(stage["programs"][stage["default"]], doc["programs"][view["programs"][role]])
        decoder = doc["programs"][view["programs"]["decode"]]
        self.assertEqual(files[profile["tokenizer"]], "tokenizer.json")
        self.assertEqual(files[profile["alignment"]["tokenizer"]], "alignment_tokenizer/tokenizer.json")
        feedback = stage["interfaces"]["feedback"]["parameters"]["bindings"]
        for name, axis in profile["epoch"]["feedback"].items():
            self.assertEqual(feedback[name]["initial"], "zeros")
            self.assertEqual(feedback[name]["hints"]["recurrence"]["axis"], axis)
        carries = decoder["inputs"].keys() & decoder["outputs"].keys()
        self.assertEqual(carries, profile["epoch"]["feedback"].keys())
        self.assertEqual(profile["vocab_size"], decoder["outputs"]["logits"]["shape"][-1])

    def test_all_graphs_have_workflows(self):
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
            self.assertEqual(doc["schema_version"], "v3", path)
            program = doc["programs"][doc["default"]]
            components = {key: value["graph"] for key, value in doc["components"].items()}
            inputs, outputs = program["inputs"], program["outputs"]
            for view in doc.get("interfaces", {}).values():
                if view.get("contract") == "pkg.nxrt.text.generate@1":
                    params = view["parameters"]
                    logits = doc["programs"][view["program"]]["outputs"][params["logits"]]
                    self.assertEqual(params["vocab_size"], logits["shape"][-1], name)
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
