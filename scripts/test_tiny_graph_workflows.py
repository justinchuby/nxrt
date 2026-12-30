"""Regenerate offline graph fixtures and check the resulting v2 packages."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent


class TinyWorkflows(unittest.TestCase):
    def validate(self, directory):
        validator = os.environ.get("NXRT_VALIDATE_METADATA")
        if validator:
            subprocess.run([validator, str(directory)], check=True)

    def test_regenerated_packages(self):
        builders = [
            "codec", "diffusion", "gemma4_vlm", "gemma4_vlm_cuda",
            "gemma4_vlm_cuda_f16", "gemma4_vlm_cuda_routed", "gqa_embeds_cuda",
            "masked_diffusion", "tts", "tts_nested", "tts_nested_preembed",
            "tts_nested_prefill", "txt2img", "vlm", "vlm_image_input",
            "vlm_multibinding", "whisper", "whisper_cross_kv",
        ]
        for name in builders:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                script = SCRIPTS / f"build_tiny_{name}.py"
                command = [sys.executable, str(script)]
                if name not in {"codec", "gqa_embeds_cuda", "vlm_multibinding"} and not name.startswith("gemma4"):
                    command.append("--output")
                command.append(tmp)
                if name not in {"codec", "gqa_embeds_cuda", "masked_diffusion", "txt2img",
                                "vlm_image_input", "whisper_cross_kv"}:
                    command.append("--no-validate")
                subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
                doc = json.loads((path / "inference_metadata.yaml").read_text())
                self.assertEqual(doc["schema_version"], "v2")
                root = doc["pipeline"]["workflow"]
                declarations = root["components"].values()
                self.assertCountEqual(
                    [m["implementation"]["artifact"] for m in declarations],
                    [p.name for p in path.glob("*.onnx.textproto")],
                )
                if name == "whisper_cross_kv":
                    encoder, decoder = root["steps"][:2]
                    for part in ("key", "value"):
                        self.assertEqual(encoder["outputs"][f"present_{part}_cross_0"],
                                         decoder["inputs"][f"past_{part}_cross_0"])
                self.validate(path)

    def test_assistant_rebuild_preserves_authored_workflow(self):
        for suffix in ("", "_mixed"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                scripts = root / "scripts"
                scripts.mkdir()
                script = scripts / f"build_tiny_gemma4_assistant{suffix}.py"
                shutil.copyfile(SCRIPTS / script.name, script)
                target = root / "tests/fixtures" / ("tiny-gemma4-assistant" + suffix.replace("_", "-"))
                for path in [target / "inference_metadata.yaml", target.parent / "tiny-llm/tokenizer.json"]:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / path.relative_to(root), path)
                workflow = target / "inference_metadata.yaml"
                original = workflow.read_bytes()
                subprocess.run([sys.executable, str(script)], check=True, stdout=subprocess.DEVNULL)
                self.assertEqual(workflow.read_bytes(), original)
                self.validate(target)


if __name__ == "__main__":
    unittest.main()
