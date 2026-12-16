import pytest

from nightly_select import canonical_check_name, check_green, commit_green, required_gpu_checks, select

CUT = "2026-07-17T04:00:00Z"


def r(t, c, e="schedule"):
    return {"completed_at": t, "conclusion": c, "event": e}


def test_latest_verdict_wins_over_earlier_success():
    runs = [r("2026-07-16T10:00:00Z", "success"), r("2026-07-16T14:00:00Z", "failure")]
    assert check_green(runs, CUT) is False


def test_cancelled_is_ignored_not_a_verdict():
    runs = [r("2026-07-16T00:59:00Z", "cancelled"), r("2026-07-17T03:01:00Z", "success")]
    assert check_green(runs, CUT) is True


def test_runs_after_cut_are_invisible():
    runs = [r("2026-07-17T18:46:00Z", "success")]  # after 04:00 cut
    assert check_green(runs, CUT) is False


def test_no_runs_is_not_green():
    assert check_green([], CUT) is False


def test_commit_green_requires_all_four():
    ok = {
        "LIT Tests": [r("2026-07-16T01:00:00Z", "success")], "h100-tlx-test": [r("2026-07-17T03:01:00Z", "success")],
        "mi350-tlx-test": [r("2026-07-16T01:00:00Z",
                             "success")], "b200-tlx-test": [r("2026-07-16T01:10:00Z", "success")]
    }
    req = ["LIT Tests", "h100-tlx-test", "mi350-tlx-test", "b200-tlx-test"]
    assert commit_green(ok, req, CUT) is True
    missing = dict(ok)
    missing["b200-tlx-test"] = []
    assert commit_green(missing, req, CUT) is False


def test_select_walks_to_first_green():
    data = {
        "newest": {"LIT Tests": []},  # not green
        "older": {"LIT Tests": [r("2026-07-16T01:00:00Z", "success")]}
    }
    req = ["LIT Tests"]
    assert select(["newest", "older"], lambda s: data[s], req, CUT) == "older"


def test_select_returns_none_when_cap_exhausted():
    req = ["LIT Tests"]
    assert select(["a", "b"], lambda s: {"LIT Tests": []}, req, CUT) is None


def test_reusable_workflow_check_names():
    for platform in ("h100", "b200", "mi350"):
        name = f"{platform}-tlx-test"
        assert canonical_check_name(name) == name
        assert canonical_check_name(f"{platform} / {name}") == name
    assert canonical_check_name("LIT Tests") == "LIT Tests"
    assert canonical_check_name("unrelated / b200-tlx-test") == "unrelated / b200-tlx-test"


def test_fetch_normalizes_names_and_paginates(monkeypatch):
    import nightly_run

    pages = []

    def gh_json(path):
        pages.append(path)
        if path.endswith("page=1"):
            return {
                "check_runs": [{"name": "other"}] * 99 +
                [{"name": "b200-tlx-test", "completed_at": "2026-07-16T01:00:00Z", "conclusion": "success"}]
            }
        return {
            "check_runs":
            [{"name": "b200 / b200-tlx-test", "completed_at": "2026-07-17T01:00:00Z", "conclusion": "failure"}]
        }

    monkeypatch.setattr(nightly_run, "gh_json", gh_json)
    checks = nightly_run.fetch("sha")
    assert len(pages) == 2
    assert len(checks["b200-tlx-test"]) == 2
    assert not check_green(checks["b200-tlx-test"], CUT)


def test_release_validation_is_requested_only_for_unchecked_shas(monkeypatch):
    import nightly_run

    sha = "a" * 40
    requested = []

    def workflow_runs(path):
        assert "branch=release%2F3.9.x" in path and f"head_sha={sha}" in path
        if "/compiler.yml/" in path:
            return {"workflow_runs": [{"event": "workflow_dispatch", "status": "completed"}]}
        return {"workflow_runs": [{"event": "push", "status": "completed"}]}

    monkeypatch.setattr(nightly_run, "gh_json", workflow_runs)
    monkeypatch.setattr(nightly_run.subprocess, "run", lambda command, **kwargs: requested.append(command))
    checks = {"b200-tlx-test": [{"conclusion": "skipped"}]}
    required = {"compiler.yml": ("LIT Tests", ), "gpu-tests.yml": required_gpu_checks("")}
    nightly_run.dispatch_missing_release_checks("release/3.9.x", sha, checks, required)
    assert len(requested) == 1
    assert requested[0][-3].endswith("/gpu-tests.yml/dispatches")
    assert requested[0][-1] == "ref=release/3.9.x"


@pytest.mark.parametrize(("paused", "missing", "status", "dispatch"), [
    ("", "b200-tlx-test", "nogreen", "gpu-tests.yml"),
    ("b200", "b200-tlx-test", "ship", None),
    ("b200", "mi350-tlx-test", "nogreen", "gpu-tests.yml"),
    ("b200", "LIT Tests", "nogreen", "compiler.yml"),
])
def test_release_nightly_requires_only_enabled_gpu_checks(monkeypatch, paused, missing, status, dispatch):
    import nightly_run as nr

    sha = "a" * 40
    branch = "release/3.9.x"
    for key, value in {"NIGHTLY_BRANCH": branch, "NIGHTLY_TAG": "nightly-3.9", "GPU_CI_SKIP_PLATFORMS": paused}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(nr, "SIGNAL_REPO", "facebookexperimental/triton")
    monkeypatch.setattr(nr, "REPO", "facebookexperimental/triton")
    monkeypatch.setattr(nr, "git", lambda action, ref: sha if action == "rev-parse" else 'TRITON_VERSION = "3.9.0"')
    monkeypatch.setattr(nr, "boundary_commit", lambda tag: None)
    signals = {
        name: [r("2026-07-16T01:00:00Z", "success")]
        for name in ("h100-tlx-test", "mi350-tlx-test", "b200-tlx-test", "LIT Tests")
        if name != missing
    }
    monkeypatch.setattr(nr, "fetch", lambda ref: signals)
    monkeypatch.setattr(nr, "gh_json", lambda path: {"workflow_runs": []})
    requested, emitted = [], {}
    monkeypatch.setattr(nr.subprocess, "run", lambda command, **kwargs: requested.append(command[-3].split("/")[-2]))
    monkeypatch.setattr(nr, "emit", lambda **kwargs: emitted.update(kwargs))
    nr.main()
    assert emitted["status"] == status
    assert requested == ([dispatch] if dispatch else [])


def test_first_release_nightly_never_selects_a_main_ancestor(monkeypatch):
    import nightly_run

    def unexpected_git(*args):
        raise AssertionError(args)

    monkeypatch.setattr(nightly_run, "git", unexpected_git)
    assert nightly_run.new_commits(None, "release-head", True) == ["release-head"]
