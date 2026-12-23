#!/usr/bin/env python3
"""Pick main from GPU CI, or each release branch's last push on the previous UTC day.

For main, prefer the newest completed run with a wheel and TLX test results for every benched platform.
Record the conclusions instead of gating on them.
"""
import argparse
import datetime
import json
import os
import re
import subprocess
import urllib.parse

PLATFORMS = ("b200", "h100", "mi350")
VERDICTS = ("success", "failure", "timed_out")
REPO = os.environ.get("GH_REPO", "facebookexperimental/triton")


def pick(runs, jobs_of, platforms):
    fallback = None
    for run in runs:
        jobs = jobs_of(run)
        if not any(jobs.get(name) == "success" for name in ("build / build", "build / candidate / build")):
            continue
        ci = {p: jobs.get(f"{p} / {p}-tlx-test", "not run") for p in platforms}
        if all(s in VERDICTS for s in ci.values()):
            return run, ci
        fallback = fallback or (run, ci)
    return fallback or (None, {p: "not run" for p in platforms})


def gh(path, **query):
    url = f"repos/{REPO}/{path}?{urllib.parse.urlencode(query)}"
    return json.loads(subprocess.check_output(["gh", "api", url], text=True))


def push_runs(**query):
    return gh("actions/workflows/gpu-tests.yml/runs", branch="main", event="push", status="completed", per_page=50,
              **query)["workflow_runs"]


def jobs_of(run):
    jobs = gh(f"actions/runs/{run['id']}/jobs", filter="latest", per_page=100)["jobs"]
    return {j["name"]: j["conclusion"] for j in jobs}


def release_runs(day):
    # Create Release has no path filter. Honor pushes marked [skip ci], which
    # create no workflow run. The upstream-only job is normally skipped here,
    # so never filter on status or conclusion.
    page = 1
    while True:
        result = gh("actions/workflows/create_release.yml/runs", event="push", created=day, per_page=100, page=page)
        if result["total_count"] > 1000:
            raise RuntimeError(f"Create Release exceeds GitHub's 1000-result search limit on {day}")
        yield from result["workflow_runs"]
        if page * 100 >= result["total_count"]:
            return
        page += 1


def release_version(branch, sha):
    # Today's pushes may already have advanced the branch. Never bench the new tip.
    if subprocess.run(["git", "merge-base", "--is-ancestor", sha, f"refs/remotes/origin/{branch}"]).returncode:
        print(f"::warning::Skipping {branch}: cannot verify {sha} on the branch")
        return None
    if not subprocess.check_output(["git", "ls-tree", sha, "python/test/tlx_benchmark/test_ops_perf.py"]):
        print(f"Skipping {branch}: {sha} predates the benchmark suite")
        return None
    setup = subprocess.check_output(["git", "show", f"{sha}:setup.py"], text=True)
    return re.search(r'^TRITON_VERSION = "([0-9]+(?:\.[0-9]+)+)"', setup, re.M).group(1)


def pick_releases(day, runs, version_of):
    latest = {}
    for run in runs:
        branch = run.get("head_branch") or ""
        if (run.get("event") != "push" or run.get("path") != ".github/workflows/create_release.yml"
                or (run.get("repository") or {}).get("full_name") != REPO
                or (run.get("head_repository") or {}).get("full_name") != REPO
                or not re.fullmatch(r"release/[1-9][0-9]*\.(?:0|[1-9][0-9]*)\.x", branch)
                or not re.fullmatch(r"[0-9a-f]{40}",
                                    run.get("head_sha") or "")):
            continue
        stamp = run["created_at"]
        if datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").date() != day:
            continue
        # Reruns retain the original creation time and run ID. Use the ID to
        # break ties when GitHub records two pushes in the same second.
        if branch not in latest or (stamp, run["id"]) > (latest[branch]["created_at"], latest[branch]["id"]):
            latest[branch] = run

    releases = []
    for branch, run in sorted(latest.items()):
        sha = run["head_sha"]
        version = version_of(branch, sha)
        if version:
            releases.append({
                "branch": branch, "sha": sha, "version": version, "push_run_id": str(run["id"]), "timestamp":
                run["created_at"]
            })
    return releases


def discover_releases():
    # A retry on another day must select the same UTC window as the original nightly.
    nightly = gh(f"actions/runs/{os.environ['GITHUB_RUN_ID']}")
    day = datetime.date.fromisoformat(nightly["created_at"][:10]) - datetime.timedelta(days=1)
    releases = []
    if any(p not in os.environ.get("SKIP_PLATFORMS", "").lower() for p in PLATFORMS):
        releases = pick_releases(day, release_runs(day), release_version)
    print(f"Release pushes selected for {day} UTC: {releases}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"releases={json.dumps(releases)}\n")


def main():
    event = os.environ["EVENT_NAME"]
    platforms = [p for p in PLATFORMS if p not in os.environ.get("SKIP_PLATFORMS", "")]
    now = datetime.datetime.now(datetime.timezone.utc)
    date = os.environ.get("INPUT_DATE") or now.strftime("%Y%m%d")
    if not re.fullmatch(r"\d{8}", date):
        raise SystemExit(f"not a YYYYMMDD date: {date}")
    if event == "schedule":
        assets = {a["name"] for a in gh("releases/tags/tlx-ops-bench")["assets"]}
        if all(f"{date}.{p}.json" in assets for p in platforms):
            print(f"{date} already has every platform's summary; nothing to bench.")
            return

    sha = os.environ.get("INPUT_SHA", "")
    if sha:
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise SystemExit(f"not a full commit sha: {sha}")
        subprocess.run(["git", "merge-base", "--is-ancestor", sha, "origin/main"], check=True)
        run, ci = pick(push_runs(head_sha=sha), jobs_of, platforms)
    else:
        # A backfilled night sees only the runs main had by that night's Pacific midnight.
        cut = f"{date[:4]}-{date[4:6]}-{date[6:]}T08:00:00Z" if os.environ.get("INPUT_DATE") else now.strftime(
            "%Y-%m-%dT%H:%M:%SZ")
        run, ci = pick(push_runs(created=f"<={cut}"), jobs_of, platforms)
        if run is None:
            raise SystemExit(f"no main push run with a built wheel before {cut}")
        sha = run["head_sha"]

    setup = subprocess.check_output(["git", "show", f"{sha}:setup.py"], text=True)
    version = re.search(r'^TRITON_VERSION = "([0-9.]+)"', setup, re.M).group(1) + f".dev{date}"
    run_url = run["html_url"] if run else ""
    note = ", ".join(f"{p} {s}" for p, s in ci.items())
    print(f"Benching {version} ({sha}); TLX tests on that commit: {note}. {run_url}")
    if any(s != "success" for s in ci.values()):
        print(f"::warning::Benching a commit whose TLX tests are not all green: {note}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"version={version}\nsha={sha}\nrun_url={run_url}\n")
        out.writelines(f"ci_{p}={s}\n" for p, s in ci.items())
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        summary.write(f"Benching `{version}` at {sha}.\n\nTLX tests on that commit ([run]({run_url})): {note}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--releases", action="store_true")
    if parser.parse_args().releases:
        discover_releases()
    else:
        main()
