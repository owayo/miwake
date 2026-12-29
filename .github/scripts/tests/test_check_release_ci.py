"""Offline tests for the CI check that runs before publishing a release."""

import io
import json
import os
import runpy
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "check_release_ci.py"
REPO = "owner/repo"
SHA = "a" * 40
RUN = {
    "id": 42,
    "run_number": 7,
    "event": "push",
    "head_repository": {"full_name": REPO},
    "head_sha": SHA,
    "head_branch": "main",
    "conclusion": "success",
}
REQUIRED = (
    "Quality (ubuntu-latest)",
    "Python wheel (x86_64-unknown-linux-gnu)",
    "Python wheel (aarch64-unknown-linux-gnu)",
    "Build (x86_64-unknown-linux-gnu)",
    "Build (x86_64-unknown-linux-musl)",
    "Build (aarch64-unknown-linux-gnu)",
    "Build (aarch64-unknown-linux-musl)",
    "Build (x86_64-pc-windows-msvc)",
)
MACOS = ("Quality (macos-latest)", "Build (aarch64-apple-darwin)")
NO_RUNNER = {
    "annotation_level": "failure",
    "path": ".github",
    "message": "The job was not acquired by Runner of type hosted even after multiple attempts",
}


def jobs():
    return [
        {"name": name, "status": "completed", "conclusion": "success"}
        for name in REQUIRED + MACOS
    ]


def unassigned_jobs():
    """Reproduce the cancelled macOS jobs from CI run 325."""
    results = jobs()
    for number, job in enumerate(results[-2:], 70):
        job.update(
            id=number,
            conclusion="cancelled",
            runner_id=0,
            runner_name="",
            steps=[],
            labels=["macos-latest"],
        )
    return results


class ReleaseCiTest(unittest.TestCase):
    def run_check(self, *responses):
        with (
            # Windows で空の環境変数を復元すると消えてしまうため、辞書のコピーを使う。
            patch(
                "os.environ",
                dict(os.environ, GITHUB_REPOSITORY=REPO, GITHUB_REF_NAME="main", GITHUB_SHA=SHA),
            ),
            patch("subprocess.check_output", side_effect=responses) as gh,
            redirect_stdout(io.StringIO()) as output,
        ):
            runpy.run_path(str(SCRIPT), run_name="__main__")
        return output.getvalue(), [call.args[0] for call in gh.call_args_list]

    def check(self, runs, results, *annotations):
        return self.run_check(
            json.dumps([{"workflow_runs": runs}]),
            json.dumps([{"jobs": results}]),
            *(json.dumps([items]) for items in annotations),
        )

    def test_latest_push_or_manual_run_for_this_commit_and_branch(self):
        manual = dict(RUN, event="workflow_dispatch", run_number=8, id=43)
        unrelated = [
            dict(RUN, run_number=9, id=44, **other)
            for other in [
                {"head_sha": "b" * 40},
                {"head_branch": "dev"},
                {"event": "pull_request"},
                {"head_repository": {"full_name": "fork/repo"}},
            ]
        ]
        output, calls = self.run_check(
            json.dumps(
                [{"workflow_runs": [RUN, *unrelated]}, {"workflow_runs": [manual]}]
            ),
            json.dumps([{"jobs": jobs()[:5]}, {"jobs": jobs()[5:]}]),
        )
        for command in calls:
            self.assertEqual(command[:-1], ["gh", "api", "--paginate", "--slurp"])
        self.assertNotIn("::warning::", output)
        self.assertIn(f"repos/{REPO}/actions/workflows/ci.yml/runs", calls[0][-1])
        self.assertIn(f"head_sha={SHA}", calls[0][-1])
        self.assertIn("branch=main", calls[0][-1])
        self.assertIn(f"repos/{REPO}/actions/runs/43/jobs", calls[1][-1])
        with self.assertRaisesRegex(SystemExit, "ci.yml"):
            self.check(unrelated, jobs())

    def test_no_run_requires_manual_ci(self):
        with self.assertRaisesRegex(SystemExit, "ci.yml"):
            self.check([], [])

    def test_failure_to_fetch_jobs_blocks_release(self):
        with self.assertRaisesRegex(SystemExit, "GitHub"):
            self.run_check(
                json.dumps([{"workflow_runs": [RUN]}]),
                subprocess.CalledProcessError(1, "gh"),
            )

    def test_a_missing_job_blocks_even_if_all_reported_jobs_passed(self):
        for i, name in enumerate(REQUIRED + MACOS):
            with self.subTest(name=name):
                results = jobs()
                del results[i]
                with self.assertRaises(SystemExit) as error:
                    self.check([RUN], results)
                self.assertIn(name, str(error.exception))

    def test_every_non_macos_job_must_have_succeeded(self):
        for i, name in enumerate(REQUIRED):
            for conclusion in ("failure", "cancelled", "skipped", None):
                with self.subTest(name=name, result=conclusion):
                    results = jobs()
                    results[i].update(
                        status="completed" if conclusion else "queued",
                        conclusion=conclusion,
                    )
                    with self.assertRaises(SystemExit) as error:
                        self.check([dict(RUN, conclusion=conclusion)], results)
                    self.assertIn(name, str(error.exception))

    def test_only_unfinished_and_cancelled_macos_jobs_warn(self):
        for status, conclusion in (
            ("queued", None),
            ("in_progress", None),
            ("completed", "cancelled"),
        ):
            with self.subTest(status=status):
                results = jobs()
                for job in results[-2:]:
                    job.update(status=status, conclusion=conclusion)
                output, _ = self.check([dict(RUN, conclusion=conclusion)], results)
                for name in MACOS:
                    self.assertIn(f"::warning::{name}", output)

    def test_macos_failure_or_skip_blocks_even_when_the_other_job_is_queued(self):
        for conclusion in ("failure", "timed_out", "skipped", "neutral"):
            with self.subTest(result=conclusion), self.assertRaises(SystemExit):
                results = jobs()
                results[-1].update(status="queued", conclusion=None)
                results[-2]["conclusion"] = conclusion
                self.check([dict(RUN, conclusion=None)], results)

    def test_newer_failed_run_blocks_an_older_success(self):
        latest = dict(RUN, id=43, run_number=8, conclusion="failure")
        with self.assertRaisesRegex(SystemExit, "failure"):
            self.check([RUN, latest], jobs())

    def test_failed_run_with_only_unassigned_macos_jobs(self):
        results = unassigned_jobs()
        runs = [dict(RUN, conclusion="failure")]
        notice = dict(NO_RUNNER, annotation_level="notice", message="Queue delay")
        output, calls = self.check(runs, results, [notice, NO_RUNNER], [NO_RUNNER])
        self.assertIn("could not assign macOS runners", output)
        self.assertEqual(
            [call[-1] for call in calls[2:]],
            [f"repos/{REPO}/check-runs/{i}/annotations" for i in (70, 71)],
        )
        for annotations in (
            [],
            [notice],
            [NO_RUNNER, dict(NO_RUNNER, message="Other failure")],
            [dict(NO_RUNNER, path="source.rs")],
        ):
            with (
                self.subTest(annotations=annotations),
                self.assertRaisesRegex(SystemExit, "failure"),
            ):
                self.check(runs, results, [NO_RUNNER], annotations)

    def test_failed_run_cannot_ignore_an_assigned_or_started_macos_job(self):
        for change in (
            {"runner_id": 7},
            {"runner_name": "mac"},
            {"steps": [{"name": "Set up job"}]},
            {"labels": ["self-hosted"]},
        ):
            results = unassigned_jobs()
            results[-2].update(change)
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(SystemExit, "failure"),
            ):
                self.check([dict(RUN, conclusion="failure")], results)
