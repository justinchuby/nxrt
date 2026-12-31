"""Opt-in conformance inputs must be complete and match the recordings."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from stage_speech import stage


class SpeechFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "trace.log"
        self.package = self.root / "model.nxrtpackage"
        self.package.touch()
        self.out = self.root / "inputs"
        lines = ["NXRT_SPEECH_DESCRIPTOR {}"]
        for locale in ("en", "zh", "ja"):
            record = dict(locale=locale, rate=16000, origin=7, end=10)
            lines.append("NXRT_SPEECH_TRACE " + json.dumps(record))
            with wave.open(str(self.root / f"{locale}.wav"), "wb") as audio:
                audio.setparams((1, 2, 16000, 3, "NONE", "not compressed"))
                audio.writeframes(struct.pack("<hhh", -32768, 0, 16384))
        self.log.write_text("\n".join(lines))

    def test_converts_and_never_overwrites(self):
        stage(self.log, self.root, self.package, self.out)
        self.assertEqual((self.out / "en.pcm").read_bytes(), struct.pack("<fff", -1, 0, 0.5))
        self.assertTrue((self.out / "speech.nxrtpackage").samefile(self.package))
        self.assertEqual(json.loads((self.out / "expected.json").read_text())["zh"]["origin"], 7)
        with self.assertRaises(FileExistsError):
            stage(self.log, self.root, self.package, self.out)

    def test_rejects_missing_duplicate_or_mismatched_reference(self):
        text = self.log.read_text()
        for bad in (text.split("\n", 1)[1], text + "\n" + text, text.replace('"end": 10', '"end": 11')):
            self.log.write_text(bad)
            with self.assertRaises(ValueError):
                stage(self.log, self.root, self.package, self.out)
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
