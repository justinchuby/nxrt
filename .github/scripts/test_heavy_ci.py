import json
import subprocess
import unittest
from contextlib import redirect_stdout
from io import StringIO

import heavy_ci

PR_ENV = {"EVENT_NAME": "pull_request", "GITHUB_REPOSITORY": "o/r", "PR_NUMBER": "7"}


def pull(draft=False, labels=()):
    return json.dumps({"draft": draft, "labels": [{"name": n} for n in labels]})


def quiet(fn, *args, **kwargs):
    with redirect_stdout(StringIO()) as out:
        return fn(*args, **kwargs), out.getvalue()


class GateTest(unittest.TestCase):
    def test_non_pull_request_events_run_heavy_jobs(self):
        for event in ("push", "schedule", "workflow_dispatch"):
            heavy, _ = quiet(heavy_ci.gate, {"EVENT_NAME": event}, fetch=None)
            self.assertTrue(heavy, event)

    def test_pull_request_needs_label_and_ready_state(self):
        cases = {
            pull(labels=["ci:full"]): True,
            pull(labels=["rust"]): False,
            pull(draft=True, labels=["ci:full"]): False,
        }
        for body, expected in cases.items():
            heavy, _ = quiet(heavy_ci.gate, PR_ENV, fetch=lambda *_: body)
            self.assertIs(heavy, expected, body)

    def test_unreadable_pull_request_runs_heavy_jobs(self):
        def fail(*_):
            raise subprocess.CalledProcessError(1, "gh")

        heavy, out = quiet(heavy_ci.gate, PR_ENV, fetch=fail)
        self.assertTrue(heavy)
        self.assertIn("pull-requests: read", out)


class RerunTest(unittest.TestCase):
    ENV = {"GITHUB_REPOSITORY": "o/r", "HEAD_SHA": "abc", "PR_NUMBER": "7"}

    def fake_gh(self, runs, statuses=(), head="abc"):
        calls, statuses = [], list(statuses)

        def run_gh(*args):
            calls.append(args)
            if args[0] == "api":
                return json.dumps({"head": {"sha": head}})
            if args[:2] == ("run", "list"):
                return json.dumps(runs.get(args[args.index("--workflow") + 1], []))
            if args[:2] == ("run", "view"):
                return json.dumps({"status": statuses.pop(0)})
            return ""

        return run_gh, calls

    def test_moved_head_reruns_nothing(self):
        run_gh, calls = self.fake_gh(
            {"ci.yml": [{"databaseId": 1, "status": "completed"}]}, head="def"
        )
        code, _ = quiet(heavy_ci.rerun, self.ENV, run_gh=run_gh, sleep=lambda _: None)
        self.assertEqual(code, 0)
        self.assertEqual([c[0] for c in calls], ["api"])

    def test_reruns_completed_and_cancels_in_progress_runs(self):
        run_gh, calls = self.fake_gh(
            {
                "ci.yml": [{"databaseId": 1, "status": "completed"}],
                "bazel.yml": [{"databaseId": 2, "status": "in_progress"}],
            },
            statuses=["in_progress", "completed"],
        )
        code, _ = quiet(heavy_ci.rerun, self.ENV, run_gh=run_gh, sleep=lambda _: None)
        self.assertEqual(code, 0)
        actions = [c[:2] + c[-1:] for c in calls if c[0] == "run" and c[1] != "list"]
        self.assertEqual(
            actions,
            [
                ("run", "cancel", "2"),
                ("run", "view", "status"),
                ("run", "view", "status"),
                ("run", "rerun", "2"),
                ("run", "rerun", "1"),
            ],
        )

    def test_failure_is_reported_after_trying_every_workflow(self):
        run_gh, calls = self.fake_gh(
            {w: [{"databaseId": 9, "status": "completed"}] for w in heavy_ci.HEAVY_WORKFLOWS}
        )

        def failing(*args):
            if args[:2] == ("run", "rerun"):
                calls.append(args)
                raise subprocess.CalledProcessError(1, "gh", stderr="HTTP 403")
            return run_gh(*args)

        code, out = quiet(heavy_ci.rerun, self.ENV, run_gh=failing, sleep=lambda _: None)
        self.assertEqual(code, 1)
        self.assertEqual(sum(c[:2] == ("run", "rerun") for c in calls), 5)
        self.assertIn("HTTP 403", out)
        self.assertIn("Push a commit", out)


if __name__ == "__main__":
    unittest.main()
