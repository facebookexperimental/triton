"""Pass the wheel tested by a GPU CI run to Nightly."""
import io
import json
import os
import re
import subprocess
from urllib.parse import urlencode, urlsplit
from zipfile import ZipFile

from nightly_select import canonical_check_name, required_gpu_checks

ARTIFACT = "nightly-ci-wheel"


def artifact_name(attempt):
    return f"{ARTIFACT}-{attempt}"


def metadata(sha, url, filename, digest):
    parsed = urlsplit(url)
    if (not re.fullmatch(r"[0-9a-f]{40}", sha) or not re.fullmatch(r"fbtriton-[a-zA-Z0-9._+-]+\.whl", filename)
            or not re.fullmatch(r"[0-9a-f]{64}", digest) or parsed.scheme != "https"
            or parsed.netloc != "gha-artifacts.s3.us-east-1.amazonaws.com"
            or not parsed.path.startswith("/tritonci-artifacts/") or parsed.query or parsed.fragment):
        raise ValueError("Invalid CI wheel metadata")
    return {"sha": sha, "url": url, "filename": filename, "sha256": digest}


def gh(path):
    return json.loads(subprocess.check_output(["gh", "api", path]))


def pages(path, key, get):
    for page in range(1, 11):
        rows = get(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")[key]
        yield from rows
        if len(rows) < 100:
            return
    raise RuntimeError(f"Too many GitHub results for {path}")


def download_artifact(path):
    return subprocess.check_output(["gh", "api", "--allow-escape-sequences", path])


def find_wheel(repo, branch, sha, get=gh, download=download_artifact, *, skip_platforms=""):
    required = set(required_gpu_checks(skip_platforms))
    if not required:
        return None
    api = f"repos/{repo}/actions"
    query = urlencode({"branch": branch, "head_sha": sha, "status": "success"})
    runs = pages(f"{api}/workflows/gpu-tests.yml/runs?{query}", "workflow_runs", get)
    for run in runs:
        if (run["head_repository"]["full_name"] != repo or run["head_branch"] != branch or run["head_sha"] != sha
                or run["event"] not in ("push", "schedule", "workflow_dispatch") or run["conclusion"] != "success"):
            continue
        path = f"{api}/runs/{run['id']}"
        attempt = run["run_attempt"]
        jobs = pages(f"{path}/attempts/{attempt}/jobs", "jobs", get)
        passed = {canonical_check_name(job["name"]) for job in jobs if job["conclusion"] == "success"}
        if not required <= passed:
            continue
        name = artifact_name(attempt)
        for artifact in pages(f"{path}/artifacts", "artifacts", get):
            if artifact["name"] != name or artifact["expired"]:
                continue
            data = download(f"{api}/artifacts/{artifact['id']}/zip")
            with ZipFile(io.BytesIO(data)) as archive:
                if archive.namelist() != ["wheel.json"] or archive.getinfo("wheel.json").file_size > 4096:
                    raise ValueError("Invalid CI wheel artifact")
                wheel = json.loads(archive.read("wheel.json"))
            if (wheel["run_id"], wheel["attempt"], wheel["sha"]) != (run["id"], attempt, sha):
                raise ValueError("CI wheel does not match the tested run, attempt and commit")
            print(f"Using CI wheel from run {run['id']} attempt {attempt}")
            return metadata(wheel["sha"], wheel["url"], wheel["filename"], wheel["sha256"])
    return None


def main():
    env = os.environ
    wheel = find_wheel(env["GITHUB_REPOSITORY"], env["NIGHTLY_BRANCH"], env["SELECTED_SHA"],
                       skip_platforms=env.get("GPU_CI_SKIP_PLATFORMS", ""))
    if wheel is None:
        print(f"No tested CI wheel for {env['NIGHTLY_BRANCH']} at {env['SELECTED_SHA']}; keeping the previous Nightly")
        return
    with open(env["GITHUB_OUTPUT"], "a") as output:
        output.write(f"wheel={json.dumps(wheel)}\n")


if __name__ == "__main__":
    main()
