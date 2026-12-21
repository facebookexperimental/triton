"""GPU CI orchestration tests; no GPU, AWS account, or compiler build needed."""
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from botocore.exceptions import ClientError
import pytest
import yaml

from gpu_test_selection import (PATH_FILTERS, PAUSED_PLATFORMS, bump_ref, changed_paths, passed_push_run,
                                select_platforms)
from wheel_cache import BUCKET, LEASE_SECONDS, RETENTION_SECONDS, WheelCache, supplied_wheel

ROOT = Path(__file__).resolve().parents[2]
FILTERS = json.loads(PATH_FILTERS.read_text())


@pytest.mark.parametrize("path,expected", [
    ("lib/Dialect/Triton/Transforms/Combine.cpp", {"h100", "b200", "mi350", "mi300"}),
    ("third_party/nvidia/backend/compiler.py", {"h100", "b200"}),
    ("third_party/amd/backend/compiler.py", {"mi350", "mi300"}),
    ("third_party/tlx/ops/kernels/mm/sm100.py", {"b200"}),
    ("third_party/tlx/ops/kernels/mm/sm90.py", {"h100"}),
    ("third_party/tlx/ops/kernels/mm/gfx950.py", {"mi350"}),
    ("third_party/tlx/ops/kernels/mm/gfx942.py", {"mi300"}),
    ("python/test/unit/tlx_ops/test_mm_gfx942.py", {"mi300"}),
    ("python/test/unit/language/test_tlx_dot_hip_or_sm90.py", {"h100", "mi350", "mi300"}),
    ("python/test/unit/language/test_tlx_codegen.py", {"b200"}),
    ("README.md", set()),
    ("docs/index.rst", set()),
    ("test/Triton/ops.mlir", set()),
    (".agents/skills/example/script.py", set()),
    (".github/workflows/build.yml", {"h100", "b200", "mi350", "mi300"}),
])
def test_platform_paths(path, expected):
    selected = select_platforms([path], FILTERS)
    assert {platform for platform, enabled in selected.items() if enabled} == expected


def test_mixed_changes_and_empty_diff():
    assert all(select_platforms(["third_party/amd/new.cpp", "third_party/nvidia/new.cpp"], FILTERS).values())
    assert not any(select_platforms([], FILTERS).values())


def test_schedule_manual_and_new_branch_run_all():
    assert changed_paths("schedule", {}) is None
    assert changed_paths("workflow_dispatch", {}) is None
    assert changed_paths("push", {"before": "0" * 40}) is None


def test_bump_ref_push_and_same_repo_pr_only():
    assert bump_ref("push", {"ref": "refs/heads/scratch/meta-llvm-bump/main"}) == "scratch/meta-llvm-bump/main"
    assert bump_ref("push", {"ref": "refs/heads/main"}) is None
    pr = {
        "head": {"ref": "scratch/meta-llvm-bump/main", "repo": {"full_name": "o/r"}}, "base":
        {"repo": {"full_name": "o/r"}}
    }
    assert bump_ref("pull_request", {"pull_request": pr}) == "scratch/meta-llvm-bump/main"
    fork = {**pr, "head": {**pr["head"], "repo": {"full_name": "x/r"}}}
    assert bump_ref("pull_request", {"pull_request": fork}) is None
    assert bump_ref("schedule", {}) is None


def test_passed_push_run_needs_green_push_run_of_gpu_tests():
    run = {"event": "push", "path": ".github/workflows/gpu-tests.yml", "conclusion": "success", "html_url": "u"}
    assert passed_push_run([run]) == "u"
    assert passed_push_run([{**run, "conclusion": "failure"}]) is None
    assert passed_push_run([{**run, "event": "pull_request"}]) is None
    assert passed_push_run([{**run, "path": ".github/workflows/pre-commit.yml"}]) is None


def test_diff_uses_pr_merge_base_and_push_range(monkeypatch):
    commands = []

    def run(args, **kwargs):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, b"old.py\0new.py\0")

    monkeypatch.setattr(subprocess, "run", run)
    assert changed_paths("pull_request",
                         {"pull_request": {"base": {"sha": "base"}, "head": {"sha": "head"}}}) == ["old.py", "new.py"]
    assert commands[-1][-2:] == ["base...head", "--"]
    changed_paths("push", {"before": "before", "after": "after"})
    assert commands[-1][-3:] == ["before", "after", "--"]
    assert "--no-renames" in commands[-1]


class MemoryS3:
    """Model S3's atomic conditional writes, including competing lease holders."""

    def __init__(self):
        self.objects = {}
        self.version = 0
        self.before_put = None

    def fail(self, code):
        raise ClientError({"Error": {"Code": code}}, "test")

    def get_object(self, Bucket, Key):
        assert Bucket == BUCKET
        if Key not in self.objects:
            self.fail("NoSuchKey")
        body, etag = self.objects[Key]
        return {"Body": io.BytesIO(body), "ETag": etag}

    def put_object(self, Bucket, Key, Body, **kwargs):
        if self.before_put:
            hook, self.before_put = self.before_put, None
            hook()
        current = self.objects.get(Key)
        if kwargs.get("IfNoneMatch") == "*" and current is not None:
            self.fail("PreconditionFailed")
        if "IfMatch" in kwargs and (current is None or current[1] != kwargs["IfMatch"]):
            self.fail("PreconditionFailed")
        self.version += 1
        etag = f'"{self.version}"'
        self.objects[Key] = Body, etag
        return {"ETag": etag}

    def head_object(self, Bucket, Key):
        obj = self.get_object(Bucket, Key)
        return {"ContentLength": len(obj["Body"].read())}


@pytest.fixture
def cache():
    s3 = MemoryS3()
    now = [1000]
    cache = WheelCache(s3, {"repository": "owner/repo", "sha": "a" * 40}, clock=lambda: now[0],
                       sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    return cache, s3, now


def upload(cache):
    key = "tritonci-artifacts/run_1/fbtriton.whl"
    cache.s3.put_object(Bucket=BUCKET, Key=key, Body=b"wheel")
    return {"key": key, "size": 5, "sha256": "a" * 64}


def test_repeated_requests_reuse_published_wheel(cache):
    producer, s3, now = cache
    state, lease = producer.acquire("first")
    assert state is None and lease
    manifest = producer.publish(lease, upload(producer))
    producer.release(lease)
    state, lease = producer.acquire("second")
    assert lease is None
    assert state == manifest


def test_simultaneous_misses_have_one_producer(cache):
    producer, s3, now = cache
    other = WheelCache(s3, producer.identity, clock=producer.clock, sleep=producer.sleep)
    winner = []
    # Both callers read a missing key. The other writer wins before our PUT.
    s3.before_put = lambda: winner.append(other.acquire("winner")[1])

    def finish_other(seconds):
        other.publish(winner[0], upload(other))
        now[0] += seconds

    producer.sleep = finish_other
    state, lease = producer.acquire("loser")
    assert state["status"] == "ready" and lease is None
    assert len(winner) == 1


def test_failed_build_releases_lease_without_publishing(cache):
    producer, s3, now = cache
    _, first = producer.acquire("first")
    producer.release(first)
    state, second = producer.acquire("retry")
    assert state is None and second["etag"] != first["etag"]


def test_expired_lease_cannot_publish_or_release_its_successor(cache):
    producer, s3, now = cache
    _, first = producer.acquire("lost-runner")
    now[0] += LEASE_SECONDS + 1
    _, second = producer.acquire("replacement")
    with pytest.raises(RuntimeError, match="Lost the wheel build lease"):
        producer.publish(first, upload(producer))
    producer.release(first)
    assert producer.read()[1] == second["etag"]
    producer.publish(second, upload(producer))


@pytest.mark.parametrize("damage", ["missing", "size", "expired"])
def test_invalid_or_expired_artifacts_rebuild(cache, damage):
    producer, s3, now = cache
    _, lease = producer.acquire("first")
    wheel = upload(producer)
    producer.publish(lease, wheel)
    if damage == "missing":
        del s3.objects[wheel["key"]]
    elif damage == "size":
        s3.put_object(Bucket=BUCKET, Key=wheel["key"], Body=b"broken")
    else:
        now[0] += RETENTION_SECONDS
    state, lease = producer.acquire("retry")
    assert state is None and lease


def test_cannot_publish_missing_upload(cache):
    producer, s3, now = cache
    _, lease = producer.acquire("first")
    with pytest.raises(RuntimeError, match="Uploaded wheel is missing"):
        producer.publish(lease, {"key": "missing.whl", "sha256": "a" * 64, "size": 1})
    assert producer.read()[0]["status"] == "building"


def test_different_builds_do_not_share_a_key(cache):
    producer, s3, now = cache
    for changes in ({"sha": "b" * 40}, {"repository": "fork/repo"}, {"recipe": "new"}, {"abi": "cp313"}):
        other = WheelCache(s3, producer.identity | changes)
        assert other.key != producer.key


def test_cache_access_denied_does_not_bypass_lock(cache, monkeypatch):
    producer, s3, now = cache

    def denied(**kwargs):
        s3.fail("AccessDenied")

    monkeypatch.setattr(s3, "get_object", denied)
    with pytest.raises(ClientError, match="AccessDenied"):
        producer.acquire("first")
    assert s3.objects == {}


@pytest.mark.parametrize("state", ["missing", "building", "ready", "expired", "malformed", "denied"])
def test_fork_lookup_reuses_only_ready_wheels_and_never_writes(cache, monkeypatch, state):
    # Fork PRs have no credentials: lookup reuses a ready wheel, and anything else is a local build, not a lease.
    producer, s3, now = cache
    _, lease = producer.acquire("trusted")
    if state == "missing":
        s3.objects.clear()
    elif state in ("ready", "expired"):
        producer.publish(lease, upload(producer))
        if state == "expired":
            now[0] += RETENTION_SECONDS
    elif state == "malformed":
        s3.put_object(Bucket=BUCKET, Key=producer.key, Body=b'{"status": "ready"}')
    elif state == "denied":
        monkeypatch.setattr(s3, "get_object", lambda **kwargs: s3.fail("AccessDenied"))
    before = dict(s3.objects)
    monkeypatch.setattr(s3, "put_object", lambda **kwargs: pytest.fail("fork lookup wrote to the cache"))
    reused = WheelCache(s3, producer.identity, clock=producer.clock, sleep=producer.sleep).lookup()
    assert (reused is not None) == (state == "ready")
    assert s3.objects == before


def test_supplied_wheel_is_reused_only_for_the_exact_build():
    # A consumer skips its own build only for a wheel of exactly the identity it would build, with a usable source.
    identity = {"repository": "owner/repo", "sha": "a" * 40, "abi": "cp312", "platform": "Linux-X64", "recipe": "r"}
    artifact = {"identity": identity, "url": "", "filename": "fbtriton.whl", "sha256": "b" * 64, "artifact": "run_1"}
    s3_wheel = artifact | {"url": "https://example.org/fbtriton.whl", "artifact": ""}
    for wheel in (artifact, s3_wheel):
        assert supplied_wheel(json.dumps(wheel), identity) == wheel
    for field in identity:
        assert supplied_wheel(json.dumps(artifact), identity | {field: "other"}) is None
    for damage in ({"filename": ""}, {"sha256": "b" * 63}, {"artifact": ""}, {"url": "http://example.org/w.whl"}):
        assert supplied_wheel(json.dumps(artifact | damage), identity) is None
    assert supplied_wheel("", identity) is None


def followup_fixture():
    from fast_followup import PRODUCER_WORKFLOW
    repo, head, merge, base = "owner/triton", "1" * 40, "2" * 40, "3" * 40
    identity = {"repository": repo, "sha": merge, "abi": "cp312", "platform": "Linux-X64", "recipe": "r"}
    event = {
        "workflow_run": {
            "id": 7, "run_attempt": 2, "event": "pull_request", "conclusion": "success", "path": PRODUCER_WORKFLOW,
            "repository": {"full_name": repo}, "head_sha": head, "head_branch": "feat", "head_repository":
            {"full_name": "fork/triton", "owner": {"login": "fork"}}
        }
    }
    manifest = {
        "version": 1, "repository": repo, "run_id": 7, "run_attempt": 2, "pr_number": 5, "pr_head_sha": head,
        "test_merge_sha": merge, "wheel":
        {"identity": identity, "url": "", "filename": "fbtriton.whl", "sha256": "b" * 64, "artifact": "run_7"}
    }
    pr = {
        "number": 5, "state": "open", "head": {"sha": head, "ref": "feat", "repo": {"full_name": "fork/triton"}},
        "base": {"ref": "main", "repo": {"full_name": repo}}
    }
    return repo, event, manifest, pr, identity, (merge, base, head)


def test_followup_accepts_only_the_exact_current_producer():
    # A follow-up tests the source and wheel of exactly the successful Fast run and attempt that triggered it, while
    # that attempt, the PR head and GitHub's test merge commit are still current, with the wheel's identity recomputed
    # from the recipe at that merge commit. Realistic breaks: trusting the event or manifest without the live API
    # (an old event after a re-run, or a fork-chosen merge commit), or checking the wheel against the default
    # branch's recipe instead of the merge commit's.
    import copy
    from fast_followup import Rejected, verify
    repo, event, manifest, pr, identity, (merge, base, head) = followup_fixture()

    def check(event=event, manifest=manifest, pr=pr, parents=(merge, base, head), on_base=(base, ), recipe=identity,
              live=None, current_merge=merge, logged_merge=merge):
        live = {**event["workflow_run"], "status": "completed", **(live or {})}
        job = {
            "id":
            11, "name":
            "select", "run_attempt":
            2, "conclusion":
            "success", "steps": [{
                "name": "Run actions/checkout@v6", "started_at": "2026-11-13T01:00:00Z", "completed_at":
                "2026-11-13T01:00:02Z"
            }]
        }

        def text(path):
            assert path == f"repos/{repo}/actions/jobs/11/logs"
            return ("2026-11-13T01:00:01Z [command]/usr/bin/git log -1 --format=%H\n"
                    f"2026-11-13T01:00:01Z {logged_merge}\n")

        def api(path):
            if "/jobs?" in path:
                return {"total_count": 1, "jobs": [job]}
            if path == f"repos/{repo}/actions/runs/7":
                return live
            if path != f"repos/{repo}/pulls/5":  # another PR, e.g. one a fork's manifest names
                return {**pr, "number": int(path.rsplit("/", 1)[1]), "head": {**pr["head"], "ref": "other"}}
            return {**pr, "merge_commit_sha": current_merge}

        def git(*args):
            if args[0] == "rev-list":
                return " ".join(parents)
            if args[0] == "merge-base" and args[2] not in on_base:
                raise subprocess.CalledProcessError(1, args)
            return ""

        return verify(event, manifest, repo, api, git, lambda sha: recipe if sha == merge else None, text)

    result = check()
    assert (result["status"], result["merge"], result["base"], result["fork"]) == ("ok", merge, base, True)
    assert result["wheel"] == manifest["wheel"]

    def changed(value, path, new):
        value = copy.deepcopy(value)
        *keys, last = path
        target = value
        for key in keys:
            target = target[key]
        target[last] = new
        return value

    rejected = [
        {"manifest": changed(manifest, ["run_attempt"], 1)},
        {"manifest": changed(manifest, ["run_id"], 8)},
        {"manifest": changed(manifest, ["pr_number"], 6)},
        {"manifest": changed(manifest, ["version"], 2)},
        {"event": changed(event, ["workflow_run", "conclusion"], "failure")},
        {"event": changed(event, ["workflow_run", "event"], "workflow_dispatch")},
        {"event": changed(event, ["workflow_run", "path"], ".github/workflows/other.yml")},
        {"event": changed(event, ["workflow_run", "repository", "full_name"], "other/triton")},
        {"parents": (merge, base, "4" * 40)},
        {"parents": (merge, base)},
        {"on_base": ()},
    ]
    for case in rejected:
        with pytest.raises(Rejected):
            check(**case)
    # These checks may finish after the PR is closed for landing; an unchanged closed PR is still its source.
    assert check(pr=pr | {"state": "closed"})["status"] == "ok"
    for case in (changed(pr, ["head", "repo", "full_name"], "other/triton"), changed(pr, ["head", "ref"], "other")):
        with pytest.raises(Rejected):
            check(pr=case)
    assert check(pr=changed(pr, ["head", "sha"], "4" * 40))["status"] == "stale"
    # Base-only movement must not suppress full tests of the completed Fast source.
    assert check(live={"run_attempt": 3})["status"] == "stale"
    for current_merge in ("5" * 40, None):
        assert check(current_merge=current_merge)["merge"] == merge
        with pytest.raises(Rejected, match="producer checkout"):
            check(current_merge=current_merge, logged_merge="6" * 40)
    for live in ({"conclusion": "failure"}, {"status":
                                             "in_progress"}, {"head_sha":
                                                              "4" * 40}, {"path": ".github/workflows/other.yml"}):
        with pytest.raises(Rejected):
            check(live=live)
    other_recipe = check(recipe=identity | {"recipe": "default-branch recipe"})
    assert other_recipe["status"] == "ok" and other_recipe["wheel"] is None and other_recipe["wheel_reason"]


def test_untrusted_producer_archives_cannot_replace_trusted_files(tmp_path):
    # A follow-up downloads artifacts that a fork's Fast run uploaded, in a job holding the repository's token. It may
    # take only the one expected file from such an archive, at the path it chose; extra entries or paths must not land
    # anywhere, least of all over the trusted scripts it runs next. Realistic break: going back to `unzip`/extractall.
    import zipfile
    from fast_followup import MANIFEST_FILE, Rejected, extract_member

    trusted = tmp_path / "workspace/.github/scripts/fast_followup.py"
    trusted.parent.mkdir(parents=True)
    trusted.write_text("trusted")
    dest = tmp_path / "temp/manifest" / MANIFEST_FILE

    def archive(*members):
        path = tmp_path / "artifact.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for name in members:
                zf.writestr(name, "fork content")
        return path

    assert extract_member(archive(MANIFEST_FILE), MANIFEST_FILE, dest).read_text() == "fork content"
    dest.unlink()
    for members in ((MANIFEST_FILE, "../workspace/.github/scripts/fast_followup.py"),
                    ("../workspace/.github/scripts/fast_followup.py", ), (f"sub/{MANIFEST_FILE}", ), ()):
        with pytest.raises(Rejected):
            extract_member(archive(*members), MANIFEST_FILE, dest)
        assert not dest.exists() and trusted.read_text() == "trusted"
    with pytest.raises(Rejected):
        extract_member(archive("../x.whl"), "../x.whl", dest)
    followup = (ROOT / ".github/workflows/_fast-followup.yml").read_text()
    assert "unzip" not in followup and "extractall" not in followup


def test_fast_writes_its_manifest_with_the_standard_library_only(tmp_path):
    # Fast correctness's result job installs no Python packages, so writing the manifest must not import boto3 or
    # botocore. Realistic break: importing wheel_cache at the top of fast_followup.py.
    import os
    import sys
    code = ("import sys; sys.modules.update(boto3=None, botocore=None); import fast_followup as f, os; "
            "f.main()")
    env = os.environ | {
        "PYTHONPATH": str(ROOT / ".github/scripts"), "GITHUB_REPOSITORY": "o/r", "GITHUB_RUN_ID": "1",
        "GITHUB_RUN_ATTEMPT": "1", "PR_NUMBER": "2", "PR_HEAD_SHA": "a" * 40, "GITHUB_SHA": "b" * 40, "WHEEL": "",
        "GITHUB_OUTPUT": str(tmp_path / "output")
    }
    out = tmp_path / "m.json"
    result = subprocess.run(
        [sys.executable, "-c", code, "manifest", "--out", str(out)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(out.read_text())["run_attempt"] == 1


def test_followup_artifacts_are_pinned_to_the_producer_run():
    # Follow-ups take the manifest and wheel artifacts of exactly the producer run and name, never a similar name or
    # another run's. Realistic break: a prefix or latest-artifact match.
    from fast_followup import find_artifact, manifest_name
    name = manifest_name(1)
    artifacts = [
        {"id": 1, "name": manifest_name(10), "workflow_run": {"id": 7}},
        {"id": 2, "name": name, "workflow_run": {"id": 8}},
        {"id": 3, "name": name, "workflow_run": {"id": 7}, "expired": True},
    ]
    assert find_artifact(lambda path: {"artifacts": artifacts}, "o/r", 7, name) is None
    found = artifacts + [{"id": 4, "name": name, "workflow_run": {"id": 7}}]
    assert find_artifact(lambda path: {"artifacts": found}, "o/r", 7, name) == 4


def test_followups_never_run_pr_code_with_write_or_oidc_tokens():
    # workflow_run follow-ups get the repository's token and OIDC even for a fork's PR. So jobs that check out the
    # PR's commit or install its wheel hold read-only tokens without persisted credentials, the PR head is never
    # built, a fork's base build uses no credentials, and a cached base allocates no builder. Realistic break:
    # restoring `id-token: write` on a GPU test job or the snapshot job, or building the head in a follow-up.
    def workflow(name):
        return yaml.load((ROOT / f".github/workflows/{name}.yml").read_text(), Loader=yaml.BaseLoader)

    full, trace = workflow("gpu-tests"), workflow("tlx-codegen-trace")
    read_only = ({}, {"contents": "read"}, {"contents": "read", "actions": "read"})
    pr_code_jobs = [trace["jobs"]["snapshot"]]
    for platform in FILTERS:
        assert "id-token" not in full["jobs"][platform]["permissions"]
        pr_code_jobs += [job for job in workflow(platform)["jobs"].values() if "steps" in job]
    for job in pr_code_jobs:
        assert job.get("permissions", {}) in read_only
        for step in job["steps"]:
            if str(step.get("uses", "")).startswith("actions/checkout"):
                assert step["with"]["persist-credentials"] == "false"
    run = {
        "github.event_name": "workflow_run", "needs.resolve.result": "success", "needs.resolve.outputs.head": "a",
        "needs.resolve.outputs.head_wheel": "{}"
    }
    assert not workflow_condition(trace["jobs"]["build-head"]["if"], run)
    assert not workflow_condition(trace["jobs"]["build-head"]["if"], run | {"needs.resolve.outputs.head_wheel": ""})
    assert trace["jobs"]["build-base"]["with"]["read_only_cache"] == "${{ needs.resolve.outputs.fork == 'true' }}"
    assert not workflow_condition(trace["jobs"]["build-base"]["if"], run | {"needs.resolve.outputs.base_wheel": "{}"})
    assert workflow_condition(trace["jobs"]["build-base"]["if"], run | {"needs.resolve.outputs.base_wheel": ""})


def test_codegen_sides_install_their_own_wheel_when_head_has_no_url():
    # Each side installs its own wheel: a head wheel without a URL (a fork PR's artifact) must not borrow the base
    # wheel's S3 URL, whether the head wheel was supplied by Fast correctness or built by the trace.
    import re
    trace = yaml.load((ROOT / ".github/workflows/tlx-codegen-trace.yml").read_text(), Loader=yaml.BaseLoader)
    action = yaml.load((ROOT / ".github/actions/install-prebuilt-triton/action.yml").read_text(),
                       Loader=yaml.BaseLoader)
    snapshot = trace["jobs"]["snapshot"]
    install = next(s for s in snapshot["steps"] if s.get("name", "").startswith("Install prebuilt Triton"))
    routes = {s["name"]: s["if"] for s in action["runs"]["steps"] if s["name"].startswith("Download")}

    def evaluate(template, context):
        # Just enough of the expression language for these values: names, ==, !=, &&, || and fromJSON(...).field.
        def expression(match):
            text = re.sub(r"fromJSON\(matrix\.wheel\)\.(\w+)",
                          lambda m: repr(json.loads(context["matrix.wheel"])[m[1]]), match[1])
            text = re.sub(r"\b(?:matrix|github|inputs|needs)\.[\w.-]+", lambda m: repr(context[m[0]]), text)
            return str(eval(text.replace("&&", " and ").replace("||", " or "), {"__builtins__": {}}))

        return re.sub(r"\$\{\{(.*?)\}\}", expression, template if "${{" in template else "${{ " + template + " }}")

    fork_pr = {
        "github.run_id": "1", "github.event_name": "pull_request", "github.repository": "owner/triton",
        "github.event.pull_request.head.repo.full_name": "fork/triton"
    }
    base = {"url": "https://example.org/base.whl", "filename": "base.whl", "sha256": "b" * 64, "artifact": ""}
    for head_artifact in ("run_1", "run_1_head"):  # Fast correctness's head wheel, or the trace's own build
        head = {"url": "", "filename": "head.whl", "sha256": "a" * 64, "artifact": head_artifact}
        supplied = head_artifact == "run_1"
        context = fork_pr | {
            "needs.resolve.outputs.head_wheel": json.dumps(head) if supplied else "",
            "needs.resolve.outputs.base_wheel": ""
        }
        for side, wheel in (("head", {} if supplied else head), ("base", base)):
            context[f"needs.build-{side}.outputs.wheel"] = json.dumps(wheel) if wheel else ""
            for field in ("url", "filename", "sha256"):
                context[f"needs.build-{side}.outputs.wheel_{field}"] = wheel.get(field, "")
        entries = snapshot["strategy"]["matrix"]["include"]
        assert [entry["side"] for entry in entries] == ["head", "base"]
        for entry, expected in zip(entries, (head, base)):
            side = {"matrix.side": entry["side"], "matrix.wheel": evaluate(entry.get("wheel", "''"), context)}
            inputs = {key: evaluate(value, context | side) for key, value in install["with"].items()}
            assert (inputs["wheel-filename"], inputs["wheel-sha256"]) == (expected["filename"], expected["sha256"])
            action_context = context | {f"inputs.{key}": value for key, value in inputs.items()}
            taken = [name for name, condition in routes.items() if evaluate(condition, action_context) == "True"]
            if expected["url"]:
                assert taken == ["Download prebuilt Triton wheel from S3"] and inputs["wheel-url"] == expected["url"]
            else:
                assert taken == ["Download prebuilt Triton wheel from GitHub artifacts"]
                assert inputs["artifact-name"] == expected["artifact"]


@pytest.mark.parametrize("build_repository", [None, "triton-lang/triton"])
def test_cache_identity_uses_workflow_tooling_for_old_source_refs(tmp_path, monkeypatch, build_repository):
    import wheel_cache

    tooling = tmp_path / "tooling"
    (tooling / "scripts").mkdir(parents=True)
    (tooling / "workflows").mkdir()
    script = tooling / "scripts/wheel_cache.py"
    script.write_text("cache implementation")
    recipe = tooling / "workflows/build.yml"
    recipe.write_text("build recipe")
    source = tmp_path / "old-source"
    source.mkdir()  # This old source ref has no cache script or build workflow.
    monkeypatch.chdir(source)
    monkeypatch.setattr(wheel_cache, "__file__", str(script))
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "a" * 40)
    for key, value in {"GITHUB_REPOSITORY": "owner/repo", "RUNNER_OS": "Linux", "RUNNER_ARCH": "X64"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("TRITON_BUILD_REPOSITORY", raising=False)
    if build_repository:
        monkeypatch.setenv("TRITON_BUILD_REPOSITORY", build_repository)
    before = wheel_cache.build_identity()
    assert before["sha"] == "a" * 40
    assert before["repository"] == (build_repository or "owner/repo")
    recipe.write_text("changed build recipe")
    assert wheel_cache.build_identity()["recipe"] != before["recipe"]


@pytest.mark.parametrize(("repository", "sha", "valid"), [
    ("facebookexperimental/triton", "a" * 40, True),
    ("", "a" * 40, False),
    ("facebookexperimental/triton", "", False),
    ("facebookexperimental/triton", "main", False),
])
def test_build_requires_pinned_tooling_revision(monkeypatch, repository, sha, valid):
    workflow = yaml.load((ROOT / ".github/workflows/build.yml").read_text(), Loader=yaml.BaseLoader)
    guard, checkout = workflow["jobs"]["build"]["steps"][:2]
    assert guard["env"]["TOOLING_REPOSITORY"] == checkout["with"]["repository"]
    assert guard["env"]["TOOLING_SHA"] == checkout["with"]["ref"]
    monkeypatch.setenv("TOOLING_REPOSITORY", repository)
    monkeypatch.setenv("TOOLING_SHA", sha)
    result = subprocess.run(["bash", "-e", "-c", guard["run"]], text=True, capture_output=True)
    assert (result.returncode == 0) == valid
    if not valid:
        assert "Build tooling requires job.workflow_repository and a full job.workflow_sha" in result.stdout


def test_build_source_checkout_after_sparse_tooling(tmp_path, monkeypatch):
    workflow = yaml.load((ROOT / ".github/workflows/build.yml").read_text(), Loader=yaml.BaseLoader)
    steps = {step["name"]: step for step in workflow["jobs"]["build"]["steps"]}
    source = tmp_path / "source"
    source.mkdir()

    def git(directory, *args):
        return subprocess.run(["git", *args], cwd=directory, check=True, text=True, capture_output=True).stdout.strip()

    # A real Git checkout is needed: sparse state persists across action calls.
    files = {
        ".github/scripts/wheel_cache.py": "# tooling\n",
        ".github/workflows/build.yml": "# recipe\n",
        "cmake/llvm-info.json": '{"llvm_hash": "test"}\n',
        "cmake/amd-llvm-info.json": '{"llvm_hash": "test-amd"}\n',
        "python/requirements.txt": "setuptools\n",
        "pyproject.toml": "[build-system]\n",
    }
    for name, content in files.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    git(source, "init", "-q")
    git(source, "add", ".")
    git(source, "-c", "user.name=CI test", "-c", "user.email=ci@example.invalid", "-c", "commit.gpgsign=false",
        "commit", "-qm", "fixture")
    sha = git(source, "rev-parse", "HEAD")
    recipe_files = {
        name: "# callee recipe\n"
        for name in (".github/scripts/wheel_cache.py", ".github/workflows/build.yml")
    }
    for name, content in recipe_files.items():
        (source / name).write_text(content)
    git(source, "add", ".github")
    git(source, "-c", "user.name=CI test", "-c", "user.email=ci@example.invalid", "-c", "commit.gpgsign=false",
        "commit", "-qm", "callee recipe")
    recipe_sha = git(source, "rev-parse", "HEAD")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir()
    monkeypatch.setenv("RUNNER_TEMP", str(runner_temp))
    monkeypatch.setenv("GITHUB_ENV", str(runner_temp / "env"))

    def checkout(step):
        settings = step["with"]
        directory = workspace / settings.get("path", ".")
        directory.mkdir(parents=True, exist_ok=True)
        if not (directory / ".git").exists():
            git(directory, "init", "-q")
            git(directory, "remote", "add", "origin", str(source))
        if "sparse-checkout" in settings:
            assert settings["repository"] == "${{ job.workflow_repository }}"
            assert settings["ref"] == "${{ job.workflow_sha }}"
            git(directory, "fetch", "--depth=1", "origin", recipe_sha)
            assert settings["sparse-checkout-cone-mode"] == "false"
            git(directory, "config", "core.sparseCheckout", "true")
            (directory / ".git/info/sparse-checkout").write_text(settings["sparse-checkout"])
            git(directory, "checkout", "--force", recipe_sha)
        else:
            git(directory, "fetch", "--depth=1", "origin", sha)
            # actions/checkout@v6 disables sparse checkout, then unsets this
            # extension. Reusing a non-cone checkout reactivates its old config.
            git(directory, "sparse-checkout", "disable")
            git(directory, "config", "--local", "--unset-all", "extensions.worktreeConfig")
            git(directory, "checkout", "--force", sha)

    checkout(steps["Checkout build tooling"])
    subprocess.run(["bash", "-e", "-c", steps["Preserve build tooling outside the source checkout"]["run"]],
                   cwd=workspace, check=True)
    checkout(steps["Checkout"])
    for name, content in files.items():
        assert (workspace / name).read_text() == content
    assert (runner_temp /
            "wheel-ci/scripts/wheel_cache.py").read_text() == recipe_files[".github/scripts/wheel_cache.py"]
    assert (runner_temp / "wheel-ci/workflows/build.yml").read_text() == recipe_files[".github/workflows/build.yml"]


def test_final_check_covers_every_job():
    # The GPU tests check stands for the whole run: a failed or cancelled job anywhere fails it, and skipped jobs
    # (unselected or turned-off platforms) do not. Realistic breaks: adding a job without listing it in the final
    # job's needs, or a fail condition that misses one result.
    import itertools
    full = yaml.load((ROOT / ".github/workflows/gpu-tests.yml").read_text(), Loader=yaml.BaseLoader)
    final = full["jobs"]["gpu-tests"]
    assert set(final["needs"]) == set(full["jobs"]) - {"gpu-tests"}
    fail = next(step for step in final["steps"] if step.get("run") == "exit 1")
    assert final["steps"].index(fail) == 0
    owner = {"github.repository_owner": "facebookexperimental"}
    for results in itertools.product(("success", "skipped", "failure", "cancelled"), repeat=len(final["needs"])):
        context = owner | {f"needs.{job}.result": result for job, result in zip(final["needs"], results)}
        assert workflow_condition(final["if"], context)
        # A step condition sees its job's earlier steps, not the needs, so pass only the result list.
        failed = workflow_condition(fail["if"], {"needs.*.result": results})
        assert failed == any(result in ("failure", "cancelled") for result in results)


def test_workflows_share_one_build_and_pin_all_checkouts():

    def workflow(name):
        return yaml.load((ROOT / ".github/workflows" / f"{name}.yml").read_text(), Loader=yaml.BaseLoader)

    parent = workflow("gpu-tests")
    assert parent["jobs"]["build"]["uses"] == "./.github/workflows/build.yml"
    for platform in FILTERS:
        caller = parent["jobs"][platform]
        assert caller["needs"] == ["select", "build"]
        assert caller["with"]["wheel_url"] == "${{ needs.build.outputs.wheel_url }}"
        child = workflow(platform)
        assert set(child["on"]) == {"workflow_call"}
        assert "concurrency" not in child
        for job in child["jobs"].values():
            assert job.get("uses") != "./.github/workflows/build.yml"
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("actions/checkout"):
                    # Only the commit that triggered the run executes: the checkout pins
                    # github.sha (never a ref from inputs, CodeQL cache poisoning), and the
                    # step before it fails unless the wheel was built from that commit.
                    assert step["with"]["ref"] == "${{ github.sha }}"
                    steps = job["steps"]
                    guard = steps[steps.index(step) - 1]
                    assert guard["env"]["WHEEL_COMMIT"] == "${{ inputs.ref }}"
                    assert '"${WHEEL_COMMIT}" != "${GITHUB_SHA}"' in guard["run"] and "exit 1" in guard["run"]
                if step.get("name") == "Install Triton":
                    steps = job["steps"]
                    verify = steps[steps.index(step) - 1]
                    assert "sha256sum --check" in verify["run"]
                    assert verify["env"]["WHEEL_SHA256"] == "${{ inputs.wheel_sha256 }}"
                if step.get("uses") == "./.github/actions/install-prebuilt-triton":
                    assert step["with"]["wheel-sha256"] == "${{ inputs.wheel_sha256 }}"
                    action = yaml.load((ROOT / ".github/actions/install-prebuilt-triton/action.yml").read_text(),
                                       Loader=yaml.BaseLoader)
                    steps = action["runs"]["steps"]
                    install = next(i for i, item in enumerate(steps) if item.get("name") == "Install Triton")
                    assert "sha256sum --check" in steps[install - 1]["run"]
    assert LEASE_SECONDS > int(workflow("build")["jobs"]["build"]["timeout-minutes"]) * 60


@pytest.mark.parametrize("changed", [
    "python/test/conftest.py",
    "python/test/unit/tlx_ops/mm_test_utils.py",
    "python/triton/runtime/jit.py",
    "third_party/nvidia/backend/compiler.py",
    "third_party/amd/backend/driver.py",
    "third_party/tlx/ops/kernels/flash_attn/gfx950.py",
    "third_party/tlx/ops/kernels/flash_attn/gfx942.py",
    "unknown.py",
])
def test_execution_dependencies_keep_full_suites_on_the_gpu(changed):
    from gpu_test_selection import SUITES, test_plan as plan_tests
    suites = json.loads(SUITES.read_text())
    plan = plan_tests(["lib/Analysis/Allocation.cpp", changed], ROOT, FILTERS, suites)
    assert plan["gpu"]["b200"]["gluon"]["files"] == ["python/test/gluon"]
    assert plan["gpu"]["mi350"]["gluon"]["files"] == []
    assert plan["gpu"]["mi300"]["gluon"]["files"] == ["python/test/gluon"]
    assert plan["gpu"]["b200"]["codegen"]["files"]


def test_fixture_only_changes_do_not_skip_tests():
    from gpu_test_selection import SUITES, test_plan as plan_tests
    plan = plan_tests(["python/test/conftest.py"], ROOT, FILTERS, json.loads(SUITES.read_text()))
    for platform in plan["gpu"].values():
        assert platform["core"]["files"]
    assert plan["gpu"]["h100"]["runtime"]["files"]


def test_execution_preserves_the_selected_expression():
    from run_selected_tests import command
    plan = {"files": ["python/test/gluon/test_frontend.py"], "k": "test_a or test_b"}
    argv = command(plan, 4, "results.xml")
    assert argv[argv.index("-k") + 1] == plan["k"]
    assert "python/test/gluon/test_frontend.py" in argv
    with pytest.raises(ValueError):
        command({"files": [], "k": ""}, 1, "results.xml")


@pytest.mark.parametrize("paths,gpu_jobs", [(["lib/Analysis/Allocation.cpp"], 7), (["README.md"], 0)])
def test_run_summary_explains_actual_placement(paths, gpu_jobs):
    from gpu_test_selection import SUITES, selection_summary, test_plan as plan_tests
    plan = plan_tests(paths, ROOT, FILTERS, json.loads(SUITES.read_text()))
    summary = selection_summary(plan, "tested-sha", "Selection note")
    assert f"Planned GPU jobs: {gpu_jobs}." in summary
    assert "Selection note" in summary
    assert "Selected commit: `tested-sha`." in summary
    assert "Tested commit:" not in summary
    assert "not collected test cases" in summary


def test_unreadable_kernel_test_retains_full_coverage(tmp_path):
    from gpu_test_selection import select_kernel_tests
    path = tmp_path / "python/test/unit/language/test_tlx_unreadable.py"
    path.parent.mkdir(parents=True)
    path.symlink_to("missing-source.py")
    plan = select_kernel_tests(["third_party/tlx/tutorials/changed.py"], tmp_path)
    assert plan["kernel_only"] is False
    assert plan["correctness_mode"] == "all"


def workflow_condition(expression, context):
    import re
    expression = expression.removeprefix('${{').removesuffix('}}').strip()
    has_status = 'cancelled()' in expression or 'always()' in expression
    if not has_status and any(
            value != 'success' for key, value in context.items() if key.endswith('.result') and isinstance(value, str)):
        return False
    expression = expression.replace('!cancelled()', str(not context.get('cancelled', False)))
    expression = expression.replace('always()', 'True').replace('&&', ' and ').replace('||', ' or ')
    expression = re.sub(r"contains\(needs\.\*\.result, '(\w+)'\)",
                        lambda match: repr(match.group(1) in context['needs.*.result']), expression)
    expression = re.sub(r"contains\(vars\.(\w+), '(\w+)'\)",
                        lambda match: repr(match.group(2) in context.get('vars.' + match.group(1), '')), expression)
    expression = re.sub(r'!(?!=)', ' not ', expression)
    expression = re.sub(
        r'(github\.(?:event_name|repository_owner|event\.[\w.]+)|(?:needs|steps)\.[\w-]+\.(?:result|outputs\.[\w]+))',
        lambda match: repr(context[match.group()]), expression)
    return eval(expression, {'__builtins__': {}}, {})


def test_build_runs_only_for_successful_selection():
    full = yaml.load((ROOT / '.github/workflows/gpu-tests.yml').read_text(), Loader=yaml.BaseLoader)
    build = full['jobs']['build']
    for event in ('pull_request', 'push', 'schedule', 'workflow_dispatch'):
        run = {'github.event_name': event, 'needs.select.result': 'success', 'needs.select.outputs.build': 'true'}
        assert workflow_condition(build['if'], run)
        assert not workflow_condition(build['if'], run | {'needs.select.outputs.build': 'false'})
        assert not workflow_condition(build['if'], run | {'needs.select.result': 'failure'})


def test_gpu_tests_run_on_the_change_and_feed_the_codegen_trace():
    # GPU tests run on the PR itself, so every platform is a check on the PR. The codegen trace follows a
    # successful run and only after verifying it. Realistic break: making GPU tests depend on another workflow again.
    def workflow(name):
        return yaml.load((ROOT / f'.github/workflows/{name}.yml').read_text(), Loader=yaml.BaseLoader)

    full, trace, followup = (workflow(name) for name in ('gpu-tests', 'tlx-codegen-trace', '_fast-followup'))
    assert set(full['on']) == {'pull_request', 'push', 'schedule', 'workflow_dispatch'}
    assert full['on']['push']['branches'] == ['main', 'release/[0-9]+.[0-9]+.x']
    assert trace['on']['workflow_run'] == {'workflows': [full['name']], 'types': ['completed']}
    # The run the trace follows must publish the manifest the trace looks for, without adding a PR check.
    manifest = [
        job for job in full['jobs'].values()
        if any('fast_followup.py manifest' in step.get('run', '') for step in job.get('steps', []))
    ]
    assert manifest == [full['jobs']['gpu-tests']]
    produced = {'github.event.workflow_run.conclusion': 'success', 'github.event.workflow_run.event': 'pull_request'}
    assert workflow_condition(followup['jobs']['verify']['if'], produced)
    for change in ({'github.event.workflow_run.conclusion':
                    'failure'}, {'github.event.workflow_run.event': 'workflow_dispatch'}):
        assert not workflow_condition(followup['jobs']['verify']['if'], produced | change)
    run = {'github.event_name': 'workflow_run', 'github.repository_owner': 'facebookexperimental'}
    for status in ('ok', 'stale', 'none', ''):
        context = run | {
            'needs.followup.result': 'success' if status else 'skipped', 'needs.followup.outputs.status': status
        }
        assert workflow_condition(trace['jobs']['resolve']['if'], context) == (status == 'ok')


@pytest.mark.parametrize('skip',
                         ['', 'h100', 'b200', 'mi350', 'mi300', 'b200,mi350', 'h100, b200', 'h100,b200,mi350,mi300'])
def test_platform_skip_variable_stops_only_named_platforms(skip):
    # GPU_CI_SKIP_PLATFORMS stops the platforms it names and leaves every other selected platform running.
    # Realistic breaks: one shared condition, or a name check that matches another platform.
    full = yaml.load((ROOT / '.github/workflows/gpu-tests.yml').read_text(), Loader=yaml.BaseLoader)
    named = {item.strip() for item in skip.split(',') if item.strip()}
    for platform in ('h100', 'b200', 'mi350', 'mi300'):
        context = {
            'needs.select.result': 'success', 'needs.build.result': 'success', f'needs.select.outputs.{platform}':
            'true', 'vars.GPU_CI_SKIP_PLATFORMS': skip
        }
        assert workflow_condition(full['jobs'][platform]['if'], context) == (platform not in named)
        unselected = context | {f'needs.select.outputs.{platform}': 'false'}
        assert not workflow_condition(full['jobs'][platform]['if'], unselected)


def test_paused_platforms_stop_runs_without_repository_variables(tmp_path):
    # Fork PR runs get no repository variables, so only PAUSED_PLATFORMS keeps them off a paused platform.
    event, output, summary = (tmp_path / name for name in ("event", "output", "summary"))
    event.write_text(json.dumps({"inputs": {"platforms": ""}}))
    env = {key: value for key, value in os.environ.items() if key != "GPU_CI_SKIP_PLATFORMS"}
    env |= {
        "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_EVENT_PATH": str(event), "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(summary), "GITHUB_REPOSITORY": "facebookexperimental/triton"
    }
    subprocess.run([sys.executable, str(ROOT / ".github/scripts/gpu_test_selection.py")], cwd=ROOT, env=env, check=True,
                   capture_output=True, text=True)
    selected = dict(line.split("=", 1) for line in output.read_text().splitlines())
    for platform in ("h100", "b200", "mi350", "mi300"):
        assert selected[platform] == ("false" if platform in PAUSED_PLATFORMS else "true")
    assert ("PAUSED_PLATFORMS in gpu_test_selection.py skips" in summary.read_text()) == bool(PAUSED_PLATFORMS)
    assert "GPU_CI_SKIP_PLATFORMS skips" not in summary.read_text()


@pytest.mark.parametrize("skip,paused,platforms,on_mi350", [
    ("b200", ("b200", ), "", False),
    ("b200,mi300", ("b200", ), "", True),
    ("", ("b200", "mi300"), "", True),
    ("b200,mi300,mi350", ("b200", ), "", False),
    ("b200,mi300", ("b200", ), "h100,mi300", False),
    ("b200,mi300", ("b200", ), "mi350", True),
])
def test_mi350_runs_gluon_only_while_mi300_is_skipped_or_paused(tmp_path, monkeypatch, skip, paused, platforms,
                                                                on_mi350):
    # Gluon's AMD coverage runs on MI300. While MI300 is skipped (the variable) or paused (in code, which also covers
    # fork PRs), MI350 runs the same Gluon tests; otherwise MI350 runs none. Realistic breaks: losing AMD Gluon
    # coverage during an MI300 outage, running Gluon on both once MI300 is back, or overriding a manual platform list.
    import gpu_test_selection
    event, output, summary = (tmp_path / name for name in ("event", "output", "summary"))
    event.write_text(json.dumps({"inputs": {"platforms": platforms}}))
    monkeypatch.setattr(gpu_test_selection, "PAUSED_PLATFORMS", paused)
    monkeypatch.setattr(sys, "argv", ["gpu_test_selection.py"])
    monkeypatch.chdir(ROOT)
    for name, value in (("GITHUB_EVENT_NAME", "workflow_dispatch"), ("GITHUB_EVENT_PATH", str(event)),
                        ("GITHUB_OUTPUT", str(output)), ("GITHUB_STEP_SUMMARY", str(summary)),
                        ("GITHUB_REPOSITORY", "facebookexperimental/triton"), ("GPU_CI_SKIP_PLATFORMS", skip)):
        monkeypatch.setenv(name, value)
    gpu_test_selection.main()
    selected = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert json.loads(selected["mi350_plan"])["gluon"]["files"] == (["python/test/gluon"] if on_mi350 else [])
    mi300_runs = "mi300" not in skip and "mi300" not in paused and (not platforms or "mi300" in platforms)
    assert json.loads(selected["mi300_plan"])["gluon"]["files"] == (["python/test/gluon"] if mi300_runs else [])
    if on_mi350:
        assert selected["mi350"] == "true"
    assert ("MI350 runs the Gluon tests" in summary.read_text()) == on_mi350
    # The selector's MI350 Gluon plan runs only if mi350.yml has a job that consumes it.
    workflow = yaml.load((ROOT / ".github/workflows/mi350.yml").read_text(), Loader=yaml.BaseLoader)
    job = workflow["jobs"]["mi350-gluon-test"]
    assert "fromJSON(inputs.plan).gluon.files[0] != null" in job["if"]
    run = next(step for step in job["steps"] if step.get("id") == "run_gluon")
    assert run["with"]["suite"] == "${{ toJSON(fromJSON(inputs.plan).gluon) }}"
    assert workflow["jobs"]["issues-mi350-gluon"]["with"]["job"] == "mi350-gluon-test"


@pytest.mark.parametrize('skip', ['', 'b200', 'b200,mi350'])
def test_nightly_tritonbench_skips_platforms_named_by_the_variable(skip):
    workflow = yaml.load((ROOT / '.github/workflows/tritonbench.yml').read_text(), Loader=yaml.BaseLoader)
    for platform in ('h100', 'b200', 'mi350'):
        condition = workflow['jobs']['test']['if'].replace('inputs.platform', repr(platform))
        assert workflow_condition(condition, {'vars.GPU_CI_SKIP_PLATFORMS': skip}) == (platform not in skip)


def test_fast_runs_only_on_manual_dispatch():
    workflow = yaml.load((ROOT / ".github/workflows/fast-gpu-tests.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"workflow_dispatch"}


@pytest.mark.parametrize("paths,expected", [
    (["README.md"], set()),
    (["test/Conversion/reduce.mlir"], set()),
    (["third_party/tlx/ops/kernels/mm/sm100.py"], {"b200"}),
    (["third_party/amd/backend/compiler.py"], {"mi350", "mi300"}),
    (["python/triton/runtime/jit.py"], {"h100", "b200", "mi350", "mi300"}),
    ([".github/fast-test-suites.json"], {"h100", "b200", "mi350", "mi300"}),
    ([".github/actions/setup-test-env/action.yml"], {"h100", "b200", "mi350", "mi300"}),
    ([".github/actions/install-torchao/action.yml"], {"h100", "b200", "mi350", "mi300"}),
    (None, {"h100", "b200", "mi350", "mi300"}),
])
def test_fast_suites_preserve_affected_platform_routing(paths, expected):
    from fast_tests import select
    selected = select(paths, FILTERS)
    assert {key for key in FILTERS if selected[key]} == expected
    assert selected["cpu"] == selected["build"] == bool(expected)


@pytest.mark.parametrize("path,platform,targets", [
    ("python/test/unit/tlx_ops/test_flash_attn_gfx950.py", "mi350",
     ["python/test/unit/tlx_ops/test_flash_attn_gfx950.py::test_flash_attn_gfx950_forward_and_backward"]),
    ("python/test/unit/tlx_ops/test_mm_gfx942.py", "mi300",
     ["python/test/unit/tlx_ops/test_mm_gfx942.py::test_stream_k_matches_reference_and_is_deterministic"]),
    ("python/test/unit/tlx_ops/test_mm_sm100.py", "b200", [
        "python/test/unit/tlx_ops/test_mm_sm100.py::test_kernel_legacy_positional_launch_matches_reference",
        "python/test/unit/tlx_ops/test_mm_sm100.py::test_npot_block_n_matches_reference"
    ]),
])
def test_fast_pr_selects_corresponding_critical_tests(path, platform, targets):
    from fast_tests import fast_plan, SUITES
    suites = json.loads(SUITES.read_text())
    selected, plans = fast_plan([path], ROOT, FILTERS, suites, True)
    assert {key for key in FILTERS if selected[key]} == {platform}
    assert plans[platform]["baseline"] == suites[platform]
    assert any(group["file"] == targets[0].split("::", 1)[0] for group in plans[platform]["touched"])


@pytest.mark.parametrize("paths,narrow", [
    (["python/triton/runtime/jit.py"], True),
    (["python/test/unit/tlx_ops/conftest.py"], True),
    (["python/test/unit/tlx_ops/test_addmm_sm100.py"], True),
    ([
        "third_party/tlx/tutorials/testing/test_correctness_autows.py",
        "third_party/tlx/tutorials/blackwell_gemm_clc.py"
    ], True),
    (["python/test/unit/tlx_ops/test_addmm_sm100.py", "third_party/tlx/tutorials/blackwell_gemm_clc.py"], True),
    (["python/test/unit/tlx_ops/test_flash_attn_sm100.py"], False),
])
def test_fast_shared_unknown_and_manual_changes_retain_critical_coverage(paths, narrow):
    from fast_tests import fast_plan, SUITES
    suites = json.loads(SUITES.read_text())
    selected, plans = fast_plan(paths, ROOT, FILTERS, suites, narrow)
    assert selected["b200"] and plans["b200"]["baseline"] == suites["b200"]


@pytest.mark.parametrize("content", [
    '<testsuite/>',
    '<testsuite><testcase classname="tests.smoke" name="test_other"/></testsuite>',
    '<testsuite><testcase classname="tests.smoke" name="test_required"><skipped/></testcase></testsuite>',
    '<testsuite><testcase classname="tests.smoke" name="test_required"><failure/></testcase></testsuite>',
    '<testsuite><testcase classname="tests.smoke" name="test_required"><error/></testcase></testsuite>',
])
def test_fast_suite_requires_executed_passing_evidence(tmp_path, content):
    from fast_tests import verify_evidence
    path = tmp_path / "results.xml"
    path.write_text(content)
    with pytest.raises(ValueError):
        verify_evidence(["tests/smoke.py::test_required"], path)


def test_fast_suite_accepts_passing_parameterized_evidence(tmp_path):
    from fast_tests import verify_evidence
    path = tmp_path / "results.xml"
    path.write_text('<testsuites><testsuite><testcase classname="tests.smoke" name="test_required[fp16]"/> '
                    '<testcase classname="tests.smoke" name="test_required[bf16]"/></testsuite></testsuites>')
    assert verify_evidence(["tests/smoke.py::test_required"], path) == 2


@pytest.mark.parametrize("kernel,platform", [
    ("third_party/tlx/ops/kernels/flash_attn_mxfp8/gfx950_train.py", "mi350"),
    ("third_party/tlx/ops/kernels/flash_attn_mxfp8/sm100.py", "b200"),
])
def test_fast_baseline_unions_touched_tests_outside_the_baseline(kernel, platform):
    from fast_tests import fast_plan, SUITES
    suites = json.loads(SUITES.read_text())
    _, plans = fast_plan([kernel], ROOT, FILTERS, suites, True)
    plan = plans[platform]
    file = f"python/test/unit/tlx_ops/test_flash_attn_mxfp8_{'gfx950' if platform == 'mi350' else 'sm100'}.py"
    assert all(target.split("::", 1)[0] != file for target in suites[platform])
    assert plan["baseline"] == suites[platform]
    assert {group["file"]
            for group in plan["touched"]} == {
                file, "python/test/unit/tlx_ops/test_invariance_api.py", "python/test/unit/tlx_ops/test_launch_plan.py"
            }
    _, mixed = fast_plan(["lib/Analysis/Allocation.cpp", kernel], ROOT, FILTERS, suites, True)
    assert mixed[platform]["touched"] == plan["touched"]
    assert all(mixed[key]["baseline"] == suites[key] for key in FILTERS)


def test_fast_shared_kernel_mapping_uses_its_supported_platform():
    from fast_tests import fast_plan, SUITES
    suites = json.loads(SUITES.read_text())
    _, plans = fast_plan(["third_party/tlx/ops/kernels/bmm/gfx950_torch.py"], ROOT, FILTERS, suites, True)
    assert all(not plans[platform]["unmapped"] for platform in FILTERS)
    assert any(group["file"].endswith("test_torchtlx_bmm_gfx950.py") for group in plans["mi350"]["touched"])
    assert not plans["h100"]["touched"] and not plans["b200"]["touched"] and not plans["mi300"]["touched"]


def test_fast_shared_data_deleted_and_helper_inputs_keep_baseline(tmp_path):
    from fast_tests import fast_plan
    directory = tmp_path / "python/test/unit"
    directory.mkdir(parents=True)
    (directory / "test_new.py").write_text("def test_op():\n    assert True\n")
    (directory / "test_perf.py").write_text("import argparse\nparser = argparse.ArgumentParser()\n")
    suites = {"b200": ["test_base.py::test_baseline"], "cpu": []}
    paths = [
        "third_party/tlx/ops/_catalog.py", "third_party/tlx/ops/kernels/mm/_shapes.py", "python/test/unit/test_old.py",
        "python/test/unit/test_perf.py", "python/test/unit/test_new.py"
    ]
    _, plans = fast_plan(paths, tmp_path, {"b200": ["**"]}, suites, True)
    assert plans["b200"]["baseline"] == suites["b200"]
    assert plans["b200"]["touched"] == [{"file": "python/test/unit/test_new.py", "k": ""}]
    reasons = {item["path"]: item["reason"] for item in plans["b200"]["limited"]}
    assert reasons["python/test/unit/test_old.py"] == "deleted test input"
    assert reasons["python/test/unit/test_perf.py"] == "no pytest functions"
    assert not plans["b200"]["unmapped"]


def fast_fixture_run(tmp_path, source, environment=None, separate_baseline=False):
    import os
    import sys
    (tmp_path / "test_sample.py").write_text(source)
    plan = {
        "platform": "b200", "baseline": ["test_sample.py::test_baseline"], "touched":
        [{"file": "test_sample.py", "k": ""}], "unmapped": [], "limited": []
    }
    if separate_baseline:
        (tmp_path / "test_base.py").write_text("def test_baseline():\n    assert True\n")
        plan["baseline"] = ["test_base.py::test_baseline"]
    junit = tmp_path / "result.xml"
    result = subprocess.run(
        [
            sys.executable, "-c", "import json,sys; from pathlib import Path; from fast_tests import run_plan; "
            "run_plan(json.loads(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])",
            json.dumps(plan),
            str(tmp_path),
            str(junit)
        ], env=os.environ | {
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "PYTHONPATH": str(ROOT / ".github/scripts"),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONDONTWRITEBYTECODE": "1"
        } | (environment or {}), capture_output=True, text=True)
    manifest = json.loads(junit.with_suffix(".selection.json").read_text())
    return result, manifest


def test_fast_representatives_try_compatible_cases_without_removing_baseline(tmp_path):
    from fast_tests import verify_manifests
    result, manifest = fast_fixture_run(
        tmp_path, '''import pytest
@pytest.mark.parametrize("value", [0, 1])
def test_baseline(value):
    assert value in (0, 1)
@pytest.mark.parametrize("value", [0, 1, 2])
def test_touched(value):
    if value == 0:
        pytest.skip("incompatible parameter")
    assert value > 0
class TestNested:
    @pytest.mark.parametrize("value", [0, 1])
    def test_expected(self, value):
        if value == 0:
            pytest.xfail("unsupported parameter")
        assert value == 1
''')
    assert result.returncode == 0, result.stdout + result.stderr
    assert manifest["baseline"] == ["test_sample.py::test_baseline[0]", "test_sample.py::test_baseline[1]"]
    assert manifest["selected"] == [
        *manifest["baseline"], "test_sample.py::test_touched[1]", "test_sample.py::TestNested::test_expected[1]"
    ]
    assert len(manifest["exclusions"]) == 2
    summary = (tmp_path / "summary.md").read_text()
    assert "test_sample.py::test_baseline[0] | both | pass |" in summary
    assert "test_sample.py::test_touched[0] | touched | skipped |" in summary
    assert "test_sample.py::test_touched[1] | touched | pass |" in summary
    assert "test_sample.py::test_touched[2] | touched | not executed |" in summary
    assert "JUnit seconds" in summary
    verify_manifests([manifest])


def test_fast_failures_and_claimed_pass_integrity_still_block_coverage_warnings(tmp_path):
    import copy
    from fast_tests import verify_manifests
    result, manifest = fast_fixture_run(
        tmp_path, '''def test_baseline():
    assert True
def test_touched():
    assert True
''')
    assert result.returncode == 0, result.stdout + result.stderr
    function = "test_sample.py::test_touched"
    passing_platform = manifest | {"platform": "h100"}
    for problem in ("failed", "wrong_node", "missing_selected"):
        broken = copy.deepcopy(manifest)
        broken["unmapped"].append("unmapped_kernel.py")
        if problem == "failed":
            broken["functions"][function]["status"] = "failed"
        elif problem == "wrong_node":
            broken["functions"][function]["passed"] = broken["baseline"][0]
        else:
            broken["selected"].remove(broken["functions"][function]["passed"])
        with pytest.raises(ValueError):
            verify_manifests([broken, passing_platform])


def test_fast_failure_cannot_be_replaced_by_a_passing_parameter(tmp_path):
    result, manifest = fast_fixture_run(
        tmp_path, '''import pytest
def test_baseline():
    assert True
@pytest.mark.parametrize("value", [0, 1])
def test_touched(value):
    assert value == 1
''')
    assert result.returncode != 0
    assert manifest["functions"]["test_sample.py::test_touched"]["status"] == "failed"
    assert manifest["functions"]["test_sample.py::test_touched"]["attempts"] == 1
    assert "test_sample.py::test_touched[1]" not in manifest["selected"]
    summary = (tmp_path / "summary.md").read_text()
    assert "Run failed:" in summary
    assert "test_sample.py::test_touched[0] | touched | fail |" in summary
    assert "test_sample.py::test_touched[1] | touched | not executed |" in summary
    assert "test_sample.py::test_touched[1] | touched | pass |" not in summary


@pytest.mark.parametrize("baseline_skip", [False, True])
def test_fast_skips_never_count_as_required_coverage(tmp_path, baseline_skip):
    from fast_tests import verify_manifests
    source = '''import pytest
def test_baseline():
    %s
@pytest.mark.skipif(True, reason="unsupported platform")
def test_touched():
    assert True
''' % ('pytest.skip("baseline cannot skip")' if baseline_skip else 'assert True')
    result, manifest = fast_fixture_run(tmp_path, source)
    if baseline_skip:
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        assert manifest["functions"]["test_sample.py::test_touched"]["status"] == "excluded"
        assert manifest["functions"]["test_sample.py::test_touched"]["reason"] == "unsupported platform"
        verify_manifests([manifest])
    assert "test_sample.py::test_touched" not in manifest["selected"]


@pytest.mark.parametrize("cases", [1, 40])
def test_fast_runtime_unavailability_is_not_a_declared_exclusion(tmp_path, cases):
    from fast_tests import verify_manifests
    result, manifest = fast_fixture_run(
        tmp_path, '''import pytest
def test_baseline():
    assert True
@pytest.mark.parametrize("value", range(%d))
def test_touched(value):
    pytest.skip("required runtime dependency unavailable")
''' % cases)
    assert result.returncode == 0, result.stdout + result.stderr
    gaps = verify_manifests([manifest])
    assert [gap["target"] for gap in gaps] == ["test_sample.py::test_touched"]
    assert "test_sample.py::test_touched" not in manifest["selected"]
    summary = (tmp_path / "summary.md").read_text()
    assert "test_sample.py::test_touched[0] | touched | skipped |" in summary
    assert "required runtime dependency unavailable" in summary
    assert "runtime_unavailable" in summary if cases == 1 else "limit_reached" in summary
    import os
    import sys
    needs = {
        "select": {
            "outputs": {
                platform: "true" if platform == "b200" else "false"
                for platform in ("h100", "b200", "mi350", "mi300", "cpu")
            }
        }
    }
    verified = subprocess.run(
        [sys.executable,
         str(ROOT / ".github/scripts/fast_tests.py"), "verify", "--evidence",
         str(tmp_path)],
        env=os.environ | {"NEEDS": json.dumps(needs), "GITHUB_STEP_SUMMARY": str(tmp_path / "aggregate.md")},
        capture_output=True, text=True)
    assert verified.returncode == 0, verified.stdout + verified.stderr
    assert "Fast correctness coverage warnings" in (tmp_path / "aggregate.md").read_text()
    assert "coverage_gaps" in verified.stdout and "::warning::" in verified.stdout
    assert "test_touched" in (tmp_path / "aggregate.md").read_text()


def test_fast_platform_coverage_gaps_are_advisory_and_clear_with_a_pass(tmp_path):
    from fast_tests import verify_manifests
    source = '''import os
import pytest
@pytest.mark.skipif(os.environ["SUPPORTED"] == "no", reason="requires supported hardware")
def test_touched():
    assert True
'''
    manifests = []
    for supported in ("no", "yes"):
        result, manifest = fast_fixture_run(tmp_path, source, {"SUPPORTED": supported}, separate_baseline=True)
        assert result.returncode == 0, result.stdout + result.stderr
        manifest["platform"] = "h100" if supported == "no" else "b200"
        manifests.append(manifest)
    gaps = verify_manifests(manifests[:1])
    assert gaps and gaps[0]["target"] == "test_sample.py"
    assert "requires supported hardware" in gaps[0]["details"][0]["reason"]
    assert not verify_manifests(manifests)


@pytest.mark.parametrize("test_body", [
    "def test_touched():\n    assert True\n",
    "import unittest\nclass DownloadTest(unittest.TestCase):\n    def test_touched(self):\n        assert True\n",
])
def test_fast_collection_cannot_silently_remove_a_touched_function(tmp_path, test_body):
    from fast_tests import verify_manifests
    (tmp_path / "conftest.py").write_text('''def pytest_collection_modifyitems(items):
    items[:] = [item for item in items if item.name != "test_touched"]
''')
    result, manifest = fast_fixture_run(tmp_path, "def test_baseline():\n    assert True\n" + test_body)
    assert result.returncode == 0, result.stdout + result.stderr
    gaps = verify_manifests([manifest])
    assert gaps and gaps[0]["details"][0]["status"] == "missing"
    assert "test_touched" in gaps[0]["target"]


@pytest.mark.parametrize("event_name,requested,expected", [
    ("workflow_dispatch", "h100,mi350,mi300,cpu", ("h100", "mi350", "mi300", "cpu")),
    ("workflow_dispatch", " b200, b200 ", ("b200", )),
    ("workflow_dispatch", "cpu", ("cpu", )),
    ("workflow_dispatch", "", None),
    ("pull_request", "h100", None),
    ("push", "h100", None),
    ("schedule", "h100", None),
    ("workflow_run", "h100", None),
])
def test_platform_allowlist_is_manual_only(event_name, requested, expected):
    from gpu_test_selection import manual_platforms
    assert manual_platforms(event_name, {"inputs": {"platforms": requested}}) == expected
    assert manual_platforms(event_name, {}) is None


@pytest.mark.parametrize("requested", ["h100,unknown", "h100,", ",", "true"])
def test_manual_platform_allowlist_rejects_invalid_names(requested):
    from gpu_test_selection import manual_platforms
    with pytest.raises(ValueError, match="comma-separated list"):
        manual_platforms("workflow_dispatch", {"inputs": {"platforms": requested}})


@pytest.mark.parametrize("script", ["fast_tests.py", "gpu_test_selection.py"])
@pytest.mark.parametrize("requested", ["h100,mi350,cpu", "b200", "cpu", "mi300"])
def test_manual_platform_allowlist_preserves_requested_work(tmp_path, script, requested):
    outputs = []
    for index, platforms in enumerate(("", requested)):
        event, output, summary = (tmp_path / f"{name}-{index}" for name in ("event", "output", "summary"))
        event.write_text(json.dumps({"inputs": {"platforms": platforms}}))
        command = [sys.executable, str(ROOT / ".github/scripts" / script)]
        if script == "fast_tests.py":
            command.append("select")
        subprocess.run(
            command, cwd=ROOT, env=os.environ | {
                "GITHUB_EVENT_NAME": "workflow_dispatch", "GITHUB_EVENT_PATH": str(event), "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(summary), "GITHUB_REPOSITORY": "facebookexperimental/triton",
                "GPU_CI_SKIP_PLATFORMS": "b200"
            }, check=True, capture_output=True, text=True)
        outputs.append(dict(line.split("=", 1) for line in output.read_text().splitlines()))
        assert 'GPU_CI_SKIP_PLATFORMS skips b200' in summary.read_text()
        if platforms:
            assert f"Manual platform list: {platforms}" in summary.read_text()
            assert "Other platforms are not covered" in summary.read_text()
    normal, limited = outputs
    assert normal['b200'] == limited['b200'] == 'false'
    workers = ("h100", "b200", "mi350", "mi300", "cpu") if script == "fast_tests.py" else ("h100", "b200", "mi350",
                                                                                           "mi300")
    for platform in workers:
        plan = json.loads(limited[f"{platform}_plan"])
        if platform in requested.split(","):
            assert limited[platform] == normal[platform]
            assert plan == json.loads(normal[f"{platform}_plan"])
        else:
            assert limited[platform] == "false"
            if script == "fast_tests.py":
                assert not plan["baseline"] and not plan["touched"]
            else:
                assert all(not suite["files"] for suite in plan.values())
    assert (limited["build"] == "true") == any(limited[platform] == "true" for platform in workers)


def test_trigger_skips_only_paths_selection_skips_everywhere():
    # A change that does not start the workflow can never be tested, so the trigger may skip only paths the selector
    # skips on every platform. Realistic break: a trigger rule that skips a path some platform's rules re-include,
    # such as a README inside a test action.
    from gpu_test_selection import matches
    full = yaml.load((ROOT / '.github/workflows/gpu-tests.yml').read_text(), Loader=yaml.SafeLoader)
    trigger = full[True]['pull_request']['paths']
    assert full[True]['push']['paths'] == trigger

    def included(path, rules):
        result = False
        for rule in rules:
            if matches(path, rule.removeprefix('!')):
                result = not rule.startswith('!')
        return result

    def witnesses(rule):
        pattern = rule.removeprefix('!')
        concrete = pattern.replace('**/', 'd/').replace('**', 'd/e').replace('*', 'w')
        directory = pattern.split('*')[0].rstrip('/')
        found = {concrete}
        for leaf in ('README.md', 'notes.md', 'x.py', 'x.mlir'):
            found.add(f'{directory}/{leaf}' if directory else leaf)
        return found

    rules = trigger + [rule for patterns in FILTERS.values() for rule in patterns]
    paths = {path for rule in rules for path in witnesses(rule)}
    paths |= set(subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines())
    skipped = sorted(path for path in paths if not included(path, trigger))
    assert skipped, 'the trigger skips nothing'
    for path in skipped:
        assert not any(included(path, patterns) for patterns in FILTERS.values()), f'trigger skips selected {path}'


@pytest.mark.parametrize("event,stops", [("pull_request", True), ("push", False), ("schedule", False),
                                         ("workflow_dispatch", False)])
def test_only_pull_requests_stop_at_the_first_failure(monkeypatch, event, stops):
    # A PR reports its first failure sooner, while pushes and schedules must run every selected test so issue filing
    # sees every failure. Realistic breaks: stopping every run early, or losing the stop on PRs.
    import sys
    import run_selected_tests
    calls = []
    monkeypatch.setattr(run_selected_tests.subprocess, "run", lambda argv, **kwargs: calls.append(argv))
    monkeypatch.setattr(sys, "argv", ["run_selected_tests.py", "--workers", "8", "--junit", "r.xml"])
    monkeypatch.setenv("TEST_SUITE", json.dumps({"files": ["python/test/unit/runtime/"], "k": ""}))
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    run_selected_tests.main()
    assert ("--maxfail=1" in calls[0]) == stops


def render(text, context):
    """A workflow string with its ${{ }} expressions evaluated (github context names, literals, &&, ||)."""

    def evaluate(expression):
        expression = re.sub(r"\bgithub\.[\w.]+", lambda match: repr(context[match.group()]), expression)
        expression = expression.replace("&&", " and ").replace("||", " or ")
        return eval(expression, {"__builtins__": {}})

    return re.sub(r"\$\{\{(.*?)\}\}", lambda match: str(evaluate(match.group(1))), text, flags=re.S)


def test_closing_a_pr_cancels_its_gpu_tests_run():
    # A closed PR's run would keep its place in the GPU queues to test a change that has either landed, so main's runs
    # test it, or been dropped. The close run joins the PR's concurrency group in gpu-tests.yml, which cancels that run.
    # Realistic breaks: the two groups drifting apart, the close run joining the group without cancelling, or a switch
    # to pull_request_target, which GitHub does not start in this public repository.
    cancel = yaml.load((ROOT / ".github/workflows/gpu-tests-cancel-on-close.yml").read_text(), Loader=yaml.BaseLoader)
    full = yaml.load((ROOT / ".github/workflows/gpu-tests.yml").read_text(), Loader=yaml.BaseLoader)
    assert cancel["on"] == {"pull_request": {"types": ["closed"]}}
    context = {"github.event.pull_request.number": "123", "github.run_id": "9"}
    assert render(cancel["concurrency"]["group"], context) == render(full["concurrency"]["group"], context)
    assert cancel["concurrency"]["cancel-in-progress"] == "true"
