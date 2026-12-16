#!/usr/bin/env python3
"""Choose the newest tested commit after a branch's published nightly."""
import datetime
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from urllib.parse import urlencode

from nightly_select import canonical_check_name, required_gpu_checks, select

REPO = os.environ.get("GITHUB_REPOSITORY", "facebookexperimental/triton")
SIGNAL_REPO = os.environ.get("TRITON_SIGNAL_REPO") or REPO
CAP = 100


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def gh_json(path, *args, missing_ok=False):
    run = subprocess.run(["gh", "api", path, *args], capture_output=True, text=True)
    if run.returncode:
        if missing_ok and "(HTTP 404)" in run.stderr:
            return None
        run.check_returncode()
    return json.loads(run.stdout)


def boundary_commit(tag):
    release = gh_json(f"repos/{REPO}/releases/tags/{tag}", missing_ok=True)
    for asset in (release or {}).get("assets", []):
        if asset["name"] == "latest.json":
            return gh_json(asset["url"], "-H", "Accept: application/octet-stream")["commit"]
    return None


def new_commits(boundary, head, is_release):
    if not boundary and is_release:
        # The first release nightly must not walk back into main's history.
        return [head]
    scope = f"{boundary}..{head}" if boundary else head
    return git("rev-list", "--first-parent", "--max-count", str(CAP), scope).splitlines()


@lru_cache(maxsize=CAP)
def fetch(sha):
    by_check = {}
    page = 1
    while True:
        data = gh_json(f"repos/{SIGNAL_REPO}/commits/{sha}/check-runs?per_page=100&page={page}")
        checks = data["check_runs"]
        for cr in checks:
            by_check.setdefault(canonical_check_name(cr["name"]),
                                []).append({"completed_at": cr.get("completed_at"), "conclusion": cr.get("conclusion")})
        if len(checks) < 100:
            return by_check
        page += 1


def dispatch_missing_release_checks(branch, head, checks, required_by_workflow):
    for workflow, names in required_by_workflow.items():
        if all(
                any(run["conclusion"] in (None, "success", "failure", "timed_out")
                    for run in checks.get(name, []))
                for name in names):
            continue
        query = urlencode({"branch": branch, "head_sha": head, "per_page": 100})
        endpoint = f"repos/{REPO}/actions/workflows/{workflow}"
        runs = gh_json(f"{endpoint}/runs?{query}")["workflow_runs"]
        if any(run["event"] == "workflow_dispatch" or run["status"] != "completed" for run in runs):
            continue
        subprocess.run(["gh", "api", "--method", "POST", f"{endpoint}/dispatches", "-f", f"ref={branch}"], check=True)
        print(f"Requested {workflow} for {branch} at {head}", flush=True)


def emit(**values):
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for key, value in values.items():
            output.write(f"{key}={value}\n")


def main():
    branch = os.environ.get("NIGHTLY_BRANCH", "main")
    tag = os.environ.get("NIGHTLY_TAG", "nightly")
    is_release = tag != "nightly"
    now = datetime.datetime.now(datetime.timezone.utc)
    cut = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    head = git("rev-parse", "HEAD")
    boundary = boundary_commit(tag)
    shas = new_commits(boundary, head, is_release)
    if not shas:
        print(f"No new commits on {branch} since its last nightly")
        emit(status="noop")
        return
    gpu_checks = required_gpu_checks(os.environ.get("GPU_CI_SKIP_PLATFORMS", ""))
    checks = {"compiler.yml": ("LIT Tests", ), "gpu-tests.yml": gpu_checks}
    if is_release and SIGNAL_REPO == REPO == "facebookexperimental/triton":
        dispatch_missing_release_checks(branch, head, fetch(head), checks)
    sha = select(shas, fetch, (*checks["compiler.yml"], *gpu_checks), cut, CAP)
    if not sha:
        print(f"No all-green commit in {len(shas)} candidates on {branch}")
        emit(status="nogreen")
        return
    source = git("show", f"{sha}:setup.py")
    match = re.search(r'^TRITON_VERSION = "([0-9]+\.[0-9]+\.[0-9]+)"', source, re.M)
    if not match:
        raise ValueError(f"Cannot read the Triton version at {sha}")
    version = f"{match[1]}.dev{now:%Y%m%d}"
    print(f"Selected {sha} on {branch}")
    emit(status="ship", sha=sha, version=version, boundary=boundary or "")


if __name__ == "__main__":
    if sys.argv[1:] == ["--print-boundary"]:
        print(boundary_commit(os.environ["NIGHTLY_TAG"]) or "")
    else:
        main()
