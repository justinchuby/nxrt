"""Guard the trust boundaries of the checked-in GitHub Actions jobs."""

import unittest
from pathlib import Path

import yaml

from workspace_test_packages import extract_disallowed_layer_dep_edges

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"


def workflows():
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        # Keep GitHub's "on" key and boolean-like action inputs as strings.
        yield path.name, yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


class BuildSecurity(unittest.TestCase):
    def test_optional_tool_edges_stay_opt_in(self):
        for owner, dep, gate, activation in [
            ("nxrt-capi", "nxrt-engine", "workflow", "dep:nxrt-engine"),
            ("nxrt-bench", "nxrt-ep-cuda", "ablate-cuda", "nxrt-ep-cuda/fusion-ablation"),
        ]:
            edge = {"name": dep, "optional": True}
            features = {gate: sorted({f"dep:{dep}", activation}), "default": [f"{dep}?/weak"]}
            package = {"name": owner, "dependencies": [edge], "features": features, "publish": []}

            def rejected(**changes):
                return extract_disallowed_layer_dep_edges({"packages": [package | changes]})

            self.assertFalse(rejected())
            self.assertTrue(rejected(dependencies=[edge | {"optional": False}]))
            self.assertTrue(rejected(dependencies=[edge | {"kind": "build"}]))
            self.assertTrue(rejected(features=features | {"default": ["indirect"], "indirect": [gate]}))
            if owner == "nxrt-bench":
                self.assertTrue(rejected(publish=None))
                self.assertTrue(rejected(dependencies=[edge | {"name": "nxrt-ep-mlx"}]))
                self.assertTrue(rejected(name="nxrt-session"))

    def test_action_and_checkout_inputs(self):
        for filename, workflow in workflows():
            for name, job in workflow["jobs"].items():
                for step in [job, *job.get("steps", [])]:
                    if "uses" not in step:
                        continue
                    action = step["uses"]
                    with self.subTest(workflow=filename, job=name, action=action):
                        if not action.startswith("./"):
                            self.assertRegex(action, r"^[^@]+@[0-9a-f]{40}$")
                        if action.lower().startswith("actions/checkout@"):
                            self.assertEqual(step.get("with", {}).get("persist-credentials"), "false")

    def test_job_permissions(self):
        for filename, workflow in workflows():
            with self.subTest(workflow=filename):
                self.assertNotIn("pull_request_target", workflow["on"])
                self.assertEqual(workflow["permissions"], {"contents": "read"})
            for name, job in workflow["jobs"].items():
                with self.subTest(workflow=filename, job=name):
                    permissions = job.get("permissions", {})
                    self.assertIsInstance(permissions, dict)
                    writes = {k for k, v in permissions.items() if v == "write"}
                    if not writes:
                        continue
                    steps = job["steps"]
                    actions = [s.get("uses", "").split("@")[0] for s in steps]
                    if writes == {"id-token"}:
                        self.assertIn(filename, {"publish.yml", "publish-ep-plugins.yml"})
                        self.assertEqual(job["environment"], "pypi")
                        self.assertTrue(job["needs"])
                        self.assertIn("actions/download-artifact", actions)
                        self.assertIn("pypa/gh-action-pypi-publish", actions)
                        self.assertLessEqual(set(actions), {
                            "actions/download-artifact", "pypa/gh-action-pypi-publish",
                        })
                    elif writes == {"pull-requests"}:
                        self.assertEqual((filename, name), ("benchmark.yml", "comment"))
                        self.assertEqual(job["needs"], "micro-benchmarks")
                        self.assertNotIn("actions/checkout", actions)
                    elif writes == {"actions"}:
                        self.assertEqual((filename, name), ("ci-full-label.yml", "rerun"))
                        self.assertEqual(actions.count("actions/checkout"), 1)
                        checkout = steps[actions.index("actions/checkout")]
                        self.assertEqual(checkout["with"]["ref"], "${{ github.event.pull_request.base.sha }}")
                    else:
                        self.fail(f"Unreviewed write permissions: {writes}")
                    for step in steps:
                        self.assertNotIn("${{ inputs.", step.get("run", ""))
                        self.assertNotIn("${{ github.event.", step.get("run", ""))


if __name__ == "__main__":
    unittest.main()
