#!/usr/bin/env python3
"""Decide whether heavy CI jobs run, and restart them when a PR opts in.

Pushes to `main`, schedules and manual runs always run heavy jobs. A pull
request runs them only when it is ready for review and carries the `ci:full`
label, so routine PR pushes do not saturate the shared runner pool.

`gate` reads the draft state and labels from the live pull request rather than
from the event payload. A re-run reuses the original payload, so only a live
read lets a re-run see a label added after the run started.

`rerun` re-runs the latest pull-request run of every heavy workflow for the
PR's head commit. `.github/workflows/ci-full-label.yml` calls it when the label
is added. The heavy workflows do not listen for `labeled` themselves: every
unrelated label would start a run whose skipped checks replace earlier results
on the pull request, hiding a red check.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping

LABEL = "ci:full"
HEAVY_WORKFLOWS = (
    "bazel.yml",
    "ci.yml",
    "drift-ep.yml",
    "miri.yml",
    "runtime-conformance.yml",
)
CANCEL_WAIT_SECONDS = 15 * 60
POLL_SECONDS = 10


def decide(event_name: str, pull: Mapping | None) -> tuple[bool, str]:
    """Whether heavy jobs run, and why."""
    if event_name != "pull_request":
        return True, f"{event_name} runs always run heavy jobs"
    if pull is None:
        return True, "could not read the pull request, so heavy jobs run"
    if pull.get("draft"):
        return False, "draft pull request; heavy jobs run once it is ready for review"
    if LABEL not in {label.get("name") for label in pull.get("labels", [])}:
        return False, f"heavy jobs skipped; add the {LABEL} label to run them"
    return True, f"pull request carries the {LABEL} label"


def gh(*args: str) -> str:
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    ).stdout


def gate(env: Mapping[str, str], fetch: Callable[..., str] = gh) -> bool:
    event_name = env.get("EVENT_NAME", "")
    pull = None
    if event_name == "pull_request":
        endpoint = "repos/{GITHUB_REPOSITORY}/pulls/{PR_NUMBER}"
        try:
            endpoint = endpoint.format(**env)
            pull = json.loads(fetch("api", endpoint))
        except (subprocess.CalledProcessError, OSError, KeyError, ValueError) as error:
            print(
                f"::warning::Reading {endpoint} failed ({error}); running heavy "
                "jobs. Check that the job grants `pull-requests: read`."
            )
    heavy, reason = decide(event_name, pull)
    print(f"::notice::heavy={str(heavy).lower()}: {reason}")
    return heavy


def rerun(
    env: Mapping[str, str],
    run_gh: Callable[..., str] = gh,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    repo, sha = env["GITHUB_REPOSITORY"], env["HEAD_SHA"]
    try:
        pull = json.loads(run_gh("api", f"repos/{repo}/pulls/{env['PR_NUMBER']}"))
    except subprocess.CalledProcessError as error:
        print(
            f"::error::Could not read pull request {env['PR_NUMBER']}: "
            f"{(error.stderr or str(error)).strip()}. Push a commit, or re-run its "
            "runs from the Actions tab."
        )
        return 1
    head = pull["head"]["sha"]
    if head != sha:
        # Re-running the older commit's runs would cancel the newer push's
        # runs, whose gates already read the label.
        print(f"head moved from {sha} to {head}; its runs read the label themselves")
        return 0
    failures = []
    for workflow in HEAVY_WORKFLOWS:
        try:
            runs = json.loads(
                run_gh(
                    "run", "list", "-R", repo, "--workflow", workflow,
                    "--event", "pull_request", "--commit", sha, "--limit", "1",
                    "--json", "databaseId,status",
                )
            )
            if not runs:
                print(f"{workflow}: no pull_request run for {sha}; its path filter skips this change")
                continue
            run_id, status = str(runs[0]["databaseId"]), runs[0]["status"]
            if status != "completed":
                # A run only re-runs once complete, and its gate may already
                # have skipped the heavy jobs, so cancel it rather than wait.
                run_gh("run", "cancel", "-R", repo, run_id)
                waited = 0
                while status != "completed":
                    if waited >= CANCEL_WAIT_SECONDS:
                        raise TimeoutError(
                            f"run {run_id} did not finish cancelling in {waited}s"
                        )
                    sleep(POLL_SECONDS)
                    waited += POLL_SECONDS
                    status = json.loads(
                        run_gh("run", "view", "-R", repo, run_id, "--json", "status")
                    )["status"]
            run_gh("run", "rerun", "-R", repo, run_id)
            print(f"{workflow}: re-running run {run_id}")
        except (subprocess.CalledProcessError, TimeoutError) as error:
            detail = (getattr(error, "stderr", "") or str(error)).strip()
            failures.append(f"{workflow}: {detail}")
    if failures:
        print(
            "::error::Could not restart heavy CI for "
            f"{sha}:\n  " + "\n  ".join(failures) + "\nPush a commit, or re-run "
            "these runs from the Actions tab. Fork pull requests get a read-only "
            "token, so they always need one of those."
        )
        return 1
    return 0


def main(argv: list[str]) -> int:
    if argv[1:] == ["gate"]:
        heavy = gate(os.environ)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
            output.write(f"heavy={str(heavy).lower()}\n")
        return 0
    if argv[1:] == ["rerun"]:
        return rerun(os.environ)
    print(f"usage: {argv[0]} gate|rerun", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
