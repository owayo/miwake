"""Check CI for the selected commit before pushing a version or tag."""

import json
import os
import subprocess
import sys
from urllib.parse import urlencode

# ジョブの欠落を検出するため、ci.yml でジョブを追加、改名したらこの一覧も更新する。
REQUIRED = {
    "Quality (ubuntu-latest)",
    "Python wheel (x86_64-unknown-linux-gnu)",
    "Python wheel (aarch64-unknown-linux-gnu)",
    "Build (x86_64-unknown-linux-gnu)",
    "Build (x86_64-unknown-linux-musl)",
    "Build (aarch64-unknown-linux-gnu)",
    "Build (aarch64-unknown-linux-musl)",
    "Build (x86_64-pc-windows-msvc)",
}
MACOS = {"Quality (macos-latest)", "Build (aarch64-apple-darwin)"}
UNFINISHED = {"queued", "in_progress", "waiting", "pending", "requested"}
NO_RUNNER = (
    "The job was not acquired by Runner of type hosted even after multiple attempts"
)


def list_actions(path, field=None):
    try:
        data = subprocess.check_output(["gh", "api", "--paginate", "--slurp", path])
        pages = json.loads(data)
        if field:
            pages = [page[field] for page in pages]
        return [item for page in pages for item in page]
    except (subprocess.CalledProcessError, json.JSONDecodeError) as error:
        sys.exit(
            f"::error::Could not read {field or 'annotations'} from GitHub: {error}"
        )


def runner_unavailable(repo, job):
    """Confirm that GitHub cancelled the job before assigning a hosted runner."""
    if (
        job["conclusion"] != "cancelled"
        or job["runner_id"]
        or job["runner_name"]
        or job["steps"] != []
        or job["labels"] != ["macos-latest"]
    ):
        return False
    annotations = list_actions(f"repos/{repo}/check-runs/{job['id']}/annotations")
    failures = [a for a in annotations if a["annotation_level"] == "failure"]
    return bool(failures) and all(
        a["path"] == ".github" and a["message"].strip().rstrip(".") == NO_RUNNER
        for a in failures
    )


def check_jobs(jobs, conclusion, repo):
    missing = (REQUIRED | MACOS) - {job["name"] for job in jobs}
    if missing:
        sys.exit(f"::error::Missing CI jobs: {', '.join(sorted(missing))}")

    warned = []
    for job in jobs:
        name, status, result = job["name"], job["status"], job["conclusion"]
        if status == "completed" and result == "success":
            continue
        if name in MACOS and (
            (status in UNFINISHED and result is None)
            or (status == "completed" and result == "cancelled")
        ):
            print(f"::warning::{name} is {result or status}")
            warned.append(job)
            continue
        sys.exit(f"::error::{name} did not succeed ({result or status})")

    if conclusion == "cancelled" and warned:
        return
    # GitHub can mark the run as failed even when only unassigned jobs were cancelled.
    if (
        conclusion == "failure"
        and warned
        and all(runner_unavailable(repo, job) for job in warned)
    ):
        print("::warning::GitHub could not assign macOS runners. Other CI jobs passed.")
        return
    if conclusion not in (None, "success"):
        sys.exit(f"::error::CI concluded with {conclusion}")


def main():
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["GITHUB_SHA"]
    # prepare-release は既定のブランチでだけ実行する。
    branch = os.environ["GITHUB_REF_NAME"]
    actions = f"repos/{repo}/actions"
    query = urlencode({"head_sha": sha, "branch": branch})
    runs = list_actions(f"{actions}/workflows/ci.yml/runs?{query}", "workflow_runs")
    candidates = [
        run
        for run in runs
        if run["event"] in ("push", "workflow_dispatch")
        and run["head_sha"] == sha
        and run["head_branch"] == branch
        and (run["head_repository"] or {}).get("full_name") == repo
    ]
    if not candidates:
        sys.exit(
            f"::error::No CI run for {sha}. Run ci.yml manually on {branch} "
            "before starting Release."
        )

    run = max(candidates, key=lambda item: item["run_number"])
    print(f"Checking CI run {run['id']} for {sha}", flush=True)
    jobs = list_actions(f"{actions}/runs/{run['id']}/jobs?filter=latest", "jobs")
    check_jobs(jobs, run["conclusion"], repo)


if __name__ == "__main__":
    main()
