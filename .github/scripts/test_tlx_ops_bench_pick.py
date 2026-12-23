import datetime
import json
from types import SimpleNamespace

import tlx_ops_bench_pick
from tlx_ops_bench_pick import pick


def run(sha, **jobs):
    return {
        "head_sha": sha, "jobs": {"build / build": "success", **{f"{p} / {p}-tlx-test": c
                                                                 for p, c in jobs.items()}}
    }


def test_red_or_untested_platform_never_blocks_the_bench():
    runs = [run("untested", h100="success"), run("red", h100="failure", mi350="success")]
    runs[1]["jobs"]["build / candidate / build"] = runs[1]["jobs"].pop("build / build")
    chosen, ci = pick(runs, lambda r: r["jobs"], ["h100", "mi350"])
    assert chosen["head_sha"] == "red" and ci == {"h100": "failure", "mi350": "success"}
    chosen, ci = pick(runs[:1], lambda r: r["jobs"], ["h100", "mi350"])
    assert chosen["head_sha"] == "untested" and ci == {"h100": "success", "mi350": "not run"}


def test_scheduled_run_benches_a_night_without_summaries_at_any_hour(monkeypatch, tmp_path):

    class At14Utc(datetime.datetime):

        @classmethod
        def now(cls, tz=None):
            return cls(2026, 11, 20, 14, tzinfo=datetime.timezone.utc)

    sha = "a" * 40
    monkeypatch.setattr(tlx_ops_bench_pick, "datetime", SimpleNamespace(datetime=At14Utc, timezone=datetime.timezone))
    monkeypatch.setattr(tlx_ops_bench_pick, "gh", lambda path, **query: {"assets": []})
    monkeypatch.setattr(tlx_ops_bench_pick, "push_runs", lambda **query: [{"head_sha": sha, "html_url": "url"}])
    monkeypatch.setattr(tlx_ops_bench_pick, "jobs_of", lambda r: run(sha, h100="success")["jobs"])
    monkeypatch.setattr(tlx_ops_bench_pick.subprocess, "check_output", lambda *a, **k: 'TRITON_VERSION = "3.9.0"\n')
    output = tmp_path / "output"
    output.write_text("")
    for name, value in {
            "EVENT_NAME": "schedule", "SKIP_PLATFORMS": "b200 mi350", "INPUT_DATE": "", "INPUT_SHA": "",
            "GITHUB_OUTPUT": str(output), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary")
    }.items():
        monkeypatch.setenv(name, value)
    tlx_ops_bench_pick.main()
    assert f"sha={sha}\n" in output.read_text()


def release_push(run_id, branch="release/3.9.x", stamp="2026-12-31T00:00:00Z", **changes):
    repo = {"full_name": tlx_ops_bench_pick.REPO}
    return {
        "id": run_id, "head_branch": branch, "head_sha": f"{run_id:040x}", "created_at": stamp, "event": "push", "path":
        ".github/workflows/create_release.yml", "repository": repo, "head_repository": repo, "conclusion": "skipped",
        **changes
    }


def test_release_discovery_uses_original_night_and_all_pages(monkeypatch, tmp_path):
    # A rerun must not shift the UTC window or treat a retried push as a new one.
    last = "2026-12-31T23:59:59Z"
    first_page = [release_push(i, "main") for i in range(99)] + [release_push(101, stamp=last)]
    second_page = [
        release_push(100, run_attempt=2, updated_at="2027-01-03T09:00:00Z"),
        release_push(102, stamp=last, conclusion=None),
        release_push(103, "release/15.12.x"),
        release_push(104, stamp="2027-01-01T00:00:00Z"),
        release_push(105, "release/3.8.x", stamp="2026-12-30T23:59:59Z"),
    ]

    def gh(path, **query):
        if path == "actions/runs/999":
            return {"created_at": "2027-01-01T14:02:00Z", "run_started_at": "2027-01-03T09:00:00Z"}
        assert path == "actions/workflows/create_release.yml/runs"
        assert query["event"] == "push" and str(query["created"]) == "2026-12-31" and "status" not in query
        return {"total_count": 105, "workflow_runs": {1: first_page, 2: second_page}[query["page"]]}

    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_RUN_ID", "999")
    monkeypatch.setenv("SKIP_PLATFORMS", "mi350")
    monkeypatch.setattr(tlx_ops_bench_pick, "gh", gh)
    monkeypatch.setattr(tlx_ops_bench_pick, "release_version", lambda branch, sha: "3.9.0")
    tlx_ops_bench_pick.discover_releases()
    key, value = output.read_text().split("=", 1)
    assert key == "releases"
    selected = json.loads(value)
    assert len(selected) == 2
    assert {r["branch"]: (r["sha"], r["push_run_id"], r["timestamp"])
            for r in selected} == {
                "release/3.9.x": (f"{102:040x}", "102", last),
                "release/15.12.x": (f"{103:040x}", "103", "2026-12-31T00:00:00Z"),
            }


def test_no_release_without_a_matching_push():
    other = {"full_name": "other/triton"}
    runs = [
        release_push(1, "main"),
        release_push(2, "release/3.9.0"),
        release_push(3, "release/3.9.x-extra"),
        release_push(4, repository=other),
        release_push(5, head_repository=other),
        release_push(6, event="pull_request"),
        release_push(7, path=".github/workflows/gpu-tests.yml"),
        release_push(8, head_sha="abc"),
    ]
    assert tlx_ops_bench_pick.pick_releases(datetime.date(2026, 12, 31), runs, lambda *_: "3.9.0") == []


def test_no_fallback_when_the_last_push_is_ineligible():
    # A branch rewrite or suite removal must not turn an older push into the daily sample.
    older = release_push(1)
    newer = release_push(2, stamp="2026-12-31T01:00:00Z")
    versions = {older["head_sha"]: "3.9.0", newer["head_sha"]: None}
    assert tlx_ops_bench_pick.pick_releases(datetime.date(2026, 12, 31), [newer, older],
                                            lambda branch, sha: versions[sha]) == []
