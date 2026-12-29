"""Offline checks for the Diffusers inventory audit."""

import json
import tempfile
import unittest
from pathlib import Path

import audit_diffusers_inventory as audit


class InventoryTests(unittest.TestCase):
    def test_inherited_and_explicit_constructors(self):
        with tempfile.TemporaryDirectory() as name:
            source = Path(name)
            models = source / "models"
            pipelines = source / "pipelines"
            models.mkdir()
            pipelines.mkdir()
            (models / "__init__.py").write_text(
                "from .unets import UNet, MotionAdapter\n"
                "from .transformers import Video\n"
                "from .autoencoders import Codec\n"
            )
            (pipelines / "__init__.py").write_text(
                "if TYPE_CHECKING:\n"
                "    from .video import Child, Empty, Explicit\n"
                "    from .deprecated import Old\n"
            )
            (pipelines / "video.py").write_text(
                """
raise RuntimeError("the audit must never import source")
class Base(module.DiffusionPipeline):
    def __init__(self, model: "UNet | Video", /, *, adapter: MotionAdapter): pass
class Child(Mixin, Base): pass
class Empty(Base):
    def __init__(self): pass
class Explicit(Base):
    def __init__(self, *, model: Optional[Video], vae: Codec): pass
class Old(Base): pass
"""
            )
            self.assertEqual(
                audit.inventory(source),
                {"UNet": {"Child"}, "Video": {"Child", "Explicit"}},
            )

    def test_equal_totals_do_not_hide_changed_references(self):
        expected = {"A": {"pipelines": ["First"]}, "B": {"pipelines": ["Second"]}}
        actual = {"A": {"Second"}, "C": {"First"}}
        self.assertEqual(
            audit.drift(expected, actual),
            ["- A First", "+ A Second", "- B Second", "+ C First"],
        )

    def test_log_requires_exact_passing_workflows_and_complete_run(self):
        classes = {
            "A": {"workflow": "video::joint"},
            "B": {"workflow": "video::joint"},
            "Pending": {"workflow": None},
        }
        case = "test tests::workflow::video::joint ... ok\n"
        log = case + "test result: ok. 1 passed; 0 failed\n"
        self.assertEqual(audit.check_log(classes, log), [])
        self.assertTrue(audit.check_log(classes, case))
        self.assertTrue(audit.check_log(classes, log + "test result: FAILED.\n"))
        for bad in (
            log.replace("joint", "joint_extra"),
            log.replace("... ok", "... ignored"),
        ):
            self.assertEqual(len(audit.check_log(classes, bad)), 2)

    def test_inventory_requires_placement_for_each_distinct_case(self):
        classes = {
            "First": {"workflow": "audio::aligned"},
            "Second": {"workflow": "audio::aligned"},
            "Third": {"workflow": "video::joint"},
            "Pending": {"workflow": None},
        }
        self.assertEqual(
            audit.workflow_tests(classes), ["audio::aligned", "video::joint"]
        )
        marker = "inventory placement: native-cpu [transformer=ml_drift]\n"
        audio = "---- tests::workflow::audio::aligned stdout ----\n"
        video = "---- tests::workflow::video::joint stdout ----\n"
        log = audio + marker + video + marker
        routes = {"transformer": {"provider": "ml_drift"}}
        self.assertEqual(audit.check_placements(classes, log, routes), [])
        wrong = log.replace("ml_drift", "other", 1)
        self.assertTrue(audit.check_placements(classes, wrong, routes))
        unused = {**routes, "unused": {"provider": "ml_drift"}}
        self.assertTrue(audit.check_placements(classes, log, unused))
        for other in (
            "",
            video + "inventory placement: native-cpu\n",
            video.replace("joint", "joint_extra") + marker,
            video + "---- other stdout ----\n" + marker,
        ):
            errors = audit.check_placements(classes, audio + marker * 2 + other, routes)
            self.assertEqual(errors, ["Missing plugin placement for video::joint"])

    def test_plugin_diagnostics_cannot_split_or_supply_test_evidence(self):
        classes = {"Video": {"workflow": "video::joint"}}
        with tempfile.TemporaryDirectory() as directory:
            routes = Path(directory) / "routes.json"
            routes.write_text('{"components":{"video":{"provider":"ane"}}}')
            binary = Path(directory) / "test"
            binary.write_text(
                "#!/bin/sh\n"
                "printf 'test tests::workflow::video::joint ... '\n"
                "echo 'native timing' >&2\n"
                "echo ok\n"
                "echo '---- tests::workflow::video::joint stdout ----'\n"
                "echo 'inventory placement: native-cpu [video=ane]'\n"
                "echo 'test result: ok. 1 passed; 0 failed'\n"
            )
            binary.chmod(0o700)
            self.assertEqual(audit.run_plugins(classes, binary, routes), [])
            binary.write_text(binary.read_text().replace("[video=ane]'", "[video=ane]' >&2"))
            self.assertEqual(
                audit.run_plugins(classes, binary, routes),
                ["Missing plugin placement for video::joint"],
            )

    def test_precision_summary_never_changes_a_failed_log(self):
        row = {
            "count": 6,
            "failures": 4,
            "nonfinite": 1,
            "misses_outside_fp16_reach": 2,
            "misses_within_fp16_reach": 1,
        }
        log = "---- tests::workflow::video::joint stdout ----\n"
        for vector in (1, 3):
            row.update(case="prediction", vector=vector)
            log += f"inventory precision: {json.dumps(row)}\n"
        log += "test result: FAILED.\n"
        self.assertEqual(audit.precision_summary("test result: ok.\n"), "")
        summary = audit.precision_summary(log)
        self.assertIn("Failing reference vectors: 2", summary)
        self.assertIn("8/12 values failed", summary)
        self.assertIn("2 nonfinite pairs", summary)
        self.assertIn("4 failures outside FP16 tolerance", summary)
        self.assertIn("2 failures where nearest FP16 passes", summary)
        self.assertTrue(audit.check_log({}, log))

    def test_pinned_inventory(self):
        baseline = json.loads(audit.BASELINE.read_text(encoding="utf-8"))
        self.assertRegex(baseline["revision"], r"^[0-9a-f]{40}$")
        classes = baseline["classes"]
        self.assertEqual(len(classes), 75)
        self.assertEqual(sum(len(r["pipelines"]) for r in classes.values()), 258)
        for name, record in classes.items():
            with self.subTest(name=name):
                refs = record["pipelines"]
                self.assertTrue(refs)
                self.assertEqual(refs, sorted(set(refs)))
                if record["workflow"] is not None:
                    self.assertRegex(record["workflow"], r"^\w+(?:::\w+)*$")
        self.assertEqual(
            {name for name, r in classes.items() if r["workflow"] is None},
            {"RFD4ProteinaTransformer"},
        )


if __name__ == "__main__":
    unittest.main()
