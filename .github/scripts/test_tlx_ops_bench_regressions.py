import copy
import json
import re
from urllib.parse import parse_qsl, urlsplit

import pytest

import tlx_ops_bench_dashboard as dashboard
import tlx_ops_bench_regressions as regressions
from tlx_ops_bench_regressions_shadow import replay


def night(date, value=100, *, status="ok", keys=("a", "b", "c"), direction="bwd", mode="gpu_events", **meta):
    cases = [{
        "key": key, "params": {"N": key}, "dtype": "bf16", "direction": direction, "status": status, "tlx_tflops":
        value, "ref_tflops": 20, "notes": []
    } for key in keys]
    return {
        "schema": 2, "platform": "mi350", "date": date, "sha": date * 5, "timing":
        {"latency_mode": mode, "replicates": 1}, "ops": {"flash_attn_mxfp8": {"cases": cases}}, **meta
    }


def history():
    return [night("20261101"), night("20261102"), night("20261103")]


def test_improvement_reports_the_step_once_on_common_inputs_without_a_reference_gate():
    values = {"a": 144, "b": 120, "c": 100, "new": 1}
    before, after, steady = nights_of([{"a": 100, "b": 100, "c": 100, "removed": 500}, values, values])
    before["ops"]["mm"]["cases"][0]["status"] = "noisy"
    after["ops"]["mm"]["cases"][0].update(status="pip", ref_tflops=1000)
    jump, = regressions.detect_improvements([before, after, steady])
    assert (jump["platform"], jump["op"], jump["direction"]) == ("mi350", "mm", "fwd")
    assert (jump["previous_date"], jump["date"]) == (before["date"], after["date"])
    assert (jump["previous_sha"], jump["sha"]) == (before["sha"], after["sha"])
    assert jump["range"] == f"{before['sha']}..{after['sha']}"
    assert jump["compared"] == 3
    assert jump["geomean_before"] == pytest.approx(100)
    assert jump["geomean_after"] == pytest.approx(120)
    assert jump["ratio"] == pytest.approx(1.2)
    assert [(r["key"], r["before"], r["after"]) for r in jump["top_cases"]] == [("a", 100, 144), ("b", 100, 120)]
    draft = jump["annotation"]
    assert draft["date"] == after["date"] and draft.get("pr") is None
    assert "needs attribution" in draft["detail"].lower()
    assert "20.00%" in draft["title"] and "3 common" in draft["detail"]


def test_improvement_includes_ten_percent_but_not_an_arithmetic_mean_above_ten_percent():
    # With two unchanged inputs, the third must reach 1.10 cubed.
    before = dict.fromkeys("abc", 100)
    assert len(regressions.detect_improvements(nights_of([before, {**before, "a": 133.1}]))) == 1
    assert regressions.detect_improvements(nights_of([before, {**before, "a": 133}])) == []


def test_improvements_stay_out_of_regression_filing(tmp_path, monkeypatch):
    for n in [night("20261101"), night("20261102", 110)]:
        (tmp_path / f"{n['date']}.mi350.json").write_text(json.dumps(n))
    alerts, gains = tmp_path / "regressions.json", tmp_path / "improvements.json"
    monkeypatch.setattr("sys.argv", [
        "detector",
        str(tmp_path), "--platform", "mi350", "--date", "20261102", "--out",
        str(alerts), "--improvements-out",
        str(gains), "--file-issues"
    ])
    monkeypatch.setattr(regressions, "file_issues", lambda *args: pytest.fail("A gain must not file an issue"))
    regressions.main()
    assert json.loads(alerts.read_text()) == []
    jump, = json.loads(gains.read_text())
    assert jump["ratio"] == pytest.approx(1.1)


@pytest.mark.parametrize("after", [
    night("20261102", 120, mode="wallclock"),
    night("20261102", 120, keys=("a", "b", "new")),
    night("20261102", 120, direction="fwd"),
    night("20261102", 120, platform="h100"),
    night("20261103", 120),
])
def test_improvement_requires_three_matching_cases_on_consecutive_comparable_nights(after):
    assert regressions.detect_improvements([night("20261101"), after]) == []


def test_improvement_discloses_a_host_change_even_when_the_wheel_is_unchanged(tmp_path, monkeypatch, capsys):
    before = night("20261215", governed=["NUMA node 1 (192 CPUs)"])
    after = night("20261216", 115, governed=["NUMA node 1 (128 CPUs)"], sha=before["sha"], version="3.10.0+fb")
    jump, = regressions.detect_improvements([before, after])
    assert jump["environment_before"]["governed"] == before["governed"]
    assert jump["environment_after"]["governed"] == after["governed"]
    assert jump["candidates"] == []
    summary, gains = tmp_path / "summary.json", tmp_path / "improvements.json"
    summary.write_text(json.dumps(after))
    gains.write_text(json.dumps([jump]))
    monkeypatch.setattr("sys.argv", ["dashboard", "report", str(summary), "--improvements", str(gains)])
    dashboard.main()
    report = capsys.readouterr().out
    assert "Overnight throughput gains" in report and "+15.00%" in report and "/compare/" in report
    for text in [report, jump["annotation"]["detail"]]:
        assert "Environment changed" in text and "NUMA" in text and "192 CPUs" in text and "128 CPUs" in text


def test_improvement_reports_inputs_that_failed_on_the_faster_night():
    before = night("20261101", keys="abcde")
    after = night("20261102", 120, keys="abcde")
    for case in after["ops"]["flash_attn_mxfp8"]["cases"][3:]:
        case.update(status="error", tlx_tflops=None)
    jump, = regressions.detect_improvements([before, after])
    assert (jump["valid_before"], jump["valid_after"], jump["compared"]) == (5, 3, 3)
    assert jump["dropped_keys"] == ["d", "e"]


def test_improvement_does_not_substitute_a_lower_ranked_pr_for_the_top_commit(monkeypatch):
    found = [
        {"sha": "kernel", "title": "Tune", "pr": None, "files": ["third_party/tlx/ops/kernels/mm/gfx950.py"]},
        {"sha": "compiler", "title": "Compiler", "pr": 2, "files": ["lib/Analysis/Alias.cpp"]},
    ]
    monkeypatch.setattr(dashboard, "commits", lambda a, b: found)
    jump, = regressions.detect_improvements(nights_of([dict.fromkeys("abc", 100), dict.fromkeys("abc", 115)]))
    assert [c["pr"] for c in jump["candidates"]] == [None, 2]
    assert "pr" not in jump["annotation"] and "Needs attribution" in jump["annotation"]["detail"]


@pytest.mark.parametrize("op,kernel", [("mm_mxfp", "mm_mxfp"), ("grouped_gemm_mxfp8", "grouped_gemm_mxfp")])
def test_improvement_ranks_the_platform_kernel_first_and_marks_the_pr_as_a_candidate(monkeypatch, op, kernel):
    nights = nights_of([dict.fromkeys("abc", 100), dict.fromkeys("abc", 115)])
    for n in nights:
        n["ops"][op] = n["ops"].pop("mm")
    found = [
        {"sha": "docs", "title": "Docs", "pr": 1, "files": ["README.md"]},
        {"sha": "compiler", "title": "Compiler", "pr": 2, "files": ["lib/Analysis/Alias.cpp"]},
        {"sha": "other", "title": "Other GPU", "pr": 3, "files": [f"third_party/tlx/ops/kernels/{kernel}/sm100.py"]},
        {
            "sha": "kernel", "title": "Repack scales", "pr": 4, "files":
            [f"third_party/tlx/ops/kernels/{kernel}/gfx950.py"]
        },
    ]
    monkeypatch.setattr("tlx_ops_bench_dashboard.commits", lambda a, b: found)
    jump, = regressions.detect_improvements(nights)
    assert [c["sha"] for c in jump["candidates"]] == ["kernel", "compiler"]
    assert jump["annotation"]["pr"] == 4
    assert "candidate" in jump["annotation"]["detail"].lower()


def test_improvement_draft_for_the_norm_benchmark_passes_dashboard_validation(tmp_path, monkeypatch):
    nights = series_nights({k: [100, 115] for k in "abc"})
    found = [{"sha": "bench", "title": "Norm inputs", "pr": 5, "files": ["python/test/tlx_benchmark/bench_norm.py"]}]
    monkeypatch.setattr(dashboard, "commits", lambda a, b: found)
    jump, = regressions.detect_improvements(nights)
    draft = jump["annotation"]
    assert draft["op"] == "norm_fwd" and draft["pr"] == 5
    monkeypatch.setattr(dashboard, "ANNOTATIONS", "drafts.json")
    (tmp_path / "drafts.json").write_text(json.dumps([draft]))
    assert dashboard.read_annotations(tmp_path) == [draft]


def test_shadow_replay_tracks_cases_not_titles_and_keeps_all_observations():
    alert, = regressions.detect_all(history() + [night("20261104", 40, keys=("a", "b"))])
    a, b = sorted(alert["cases"], key=lambda c: c["key"])
    tracked = regressions.episode(alert, a)
    deeper = {**a, "onset": "20261106", "baseline": 40, "current": 25}
    later = {**alert, "date": "20261106", "cases": [{**a, "current": 38}, deeper, b]}
    alerts = [alert, later]
    marker = {"number": 10, "title": regressions.issue_title(alert), "body": f"<!-- tlx-perf-episode: {tracked} -->"}
    unmarked = {"number": 11, "title": regressions.issue_title(alert), "body": None}

    report = replay(alerts, [marker, unmarked])
    assert replay(alerts, [{**marker, "title": "Renamed case A"}, unmarked]) == report
    assert report["comparability"] == "not_evaluated"
    assert report["issues_without_episode_markers"] == 1
    rows = {row["episode"]: row for row in report["episodes"]}
    assert {key: row["tracked_by"]
            for key, row in rows.items()} == {
                tracked: [10],
                regressions.episode(alert, b): [],
                regressions.episode(later, deeper): [],
            }
    assert [observation["case"]["current"] for observation in rows[tracked]["observations"]] == [40, 38]


def test_severe_throughput_loss_crosses_empty_nights_without_using_the_reference():
    gap = night("20261106", keys=())
    current = night("20261109", 30)
    current["ops"]["flash_attn_mxfp8"]["cases"][0]["ref_tflops"] = 1
    alerts = regressions.detect(history() + [gap, current])
    assert len(alerts) == 1 and alerts[0]["date"] == "20261109"
    assert len(alerts[0]["cases"]) == 3
    assert all(c["baseline"] == 100 and c["ratio"] == 0.3 for c in alerts[0]["cases"])
    assert all(c["baseline_dates"] == ["20261101", "20261102", "20261103"] for c in alerts[0]["cases"])
    stable = night("20261109", 100)
    for c in stable["ops"]["flash_attn_mxfp8"]["cases"]:
        c["ref_tflops"] = 200
    assert regressions.detect(history() + [stable]) == []


@pytest.mark.parametrize("value,status,notes,expected", [
    (70, "ok", [], 1),
    (70, "pip", ["speedup below the reference floor"], 1),
    (70.01, "ok", [], 0),
    (60, "noisy", [], 0),
    (60, "pip", ["CV 5.0% is also over the 3% limit"], 0),
])
def test_one_stable_reliable_case_losing_thirty_percent_alerts_without_cohort_confirmation(
        value, status, notes, expected):
    current = night("20261104", keys=("a", "b", "c", "d", "e"))
    baseline = [night(f"202611{day:02d}", keys=("a", "b", "c", "d", "e")) for day in range(1, 4)]
    current["ops"]["flash_attn_mxfp8"]["cases"][0].update(tlx_tflops=value, status=status, notes=notes)
    alerts = regressions.detect(baseline + [current])
    assert len(alerts) == expected
    if expected:
        assert [c["key"] for c in alerts[0]["cases"]] == ["a"]
        assert alerts[0]["confirmation_date"] is None
        assert regressions.bisect_spec(alerts[0])["required_ratio"] == 0.7
    else:
        again = copy.deepcopy(current)
        again["date"] = "20261105"
        assert regressions.detect(baseline + [current, again]) == []


def test_an_unstable_baseline_cannot_trigger_a_thirty_percent_single_night_alert():
    baseline = [night(f"202611{day:02d}", value) for day, value in enumerate((100, 160, 100), 1)]
    assert regressions.detect(baseline + [night("20261104", 70)]) == []
    assert len(regressions.detect(baseline + [night("20261104", 50)])) == 1


def test_moderate_loss_needs_two_observations_and_is_not_diluted_by_forward():
    nights = history() + [night("20261104", 85), night("20261109", 85)]
    for n in nights:
        n["ops"]["flash_attn_mxfp8"]["cases"] += night(n["date"], 100,
                                                       direction="fwd")["ops"]["flash_attn_mxfp8"]["cases"]
    alerts = regressions.detect(nights)
    assert len(alerts) == 1 and alerts[0]["direction"] == "bwd"
    assert alerts[0]["confirmation_date"] == "20261104"
    assert regressions.detect(history() + [night("20261104", 85), night("20261109", 100)]) == []


def test_cohort_confirmation_requires_the_same_cases_on_both_nights():
    nights = history()
    for n in nights:
        n["ops"]["flash_attn_mxfp8"]["cases"] += night(n["date"],
                                                       keys=("d", "e", "f"))["ops"]["flash_attn_mxfp8"]["cases"]
    nights += [night("20261104", 85), night("20261105", 85, keys=("d", "e", "f"))]
    assert regressions.detect(nights) == []


@pytest.mark.parametrize("status,notes", [("noisy", []), ("pip", ["CV 5.0% is also over the 3% limit"])])
def test_noisy_cases_need_two_severe_measurements(status, notes):
    bad = night("20261104", 30, status=status)
    for c in bad["ops"]["flash_attn_mxfp8"]["cases"]:
        c["notes"] = notes
    assert regressions.detect(history() + [bad]) == []
    again = copy.deepcopy(bad)
    again["date"] = "20261105"
    alerts = regressions.detect(history() + [bad, again])
    assert len(alerts) == 1 and "flagged noisy" in alerts[0]["reasons"][0]


def test_new_cases_errors_and_old_or_different_timing_data_cannot_supply_a_baseline():
    assert regressions.detect(history()[:2] + [night("20261104", 30)]) == []
    assert regressions.detect(history() + [night("20261201", 30)]) == []
    assert regressions.detect(history() + [night("20261104", 30, mode="wallclock")]) == []
    assert regressions.detect(history() + [night("20261104", 30, status="error")]) == []
    assert regressions.detect(history() + [night("20261104", 30, keys=("new", ))]) == []
    changed_clocks = night("20261104", 30, governed=["unlocked"])
    assert len(regressions.detect(history() + [changed_clocks])) == 1


def test_issue_filing_lists_unindexed_issues_and_deduplicates_without_closing():
    alert = regressions.detect(history() + [night("20261104", 30)])[0]
    calls = []

    def api(method, path, fields=None, paginate=False):
        calls.append((method, path, fields, paginate))
        if method == "GET":
            return [{"title": regressions.issue_title(alert)}]
        raise AssertionError("An already tracked regression must not write")

    assert regressions.file_issues([alert], "o/r", "run", api) == []
    assert calls == [("GET", "repos/o/r/issues?state=open&per_page=100", None, True)]
    calls.clear()

    def create(method, path, fields=None, paginate=False):
        calls.append((method, path, fields))
        if "/commits/" in path:
            return {"commit": {"committer": {"date": "2026-11-03T23:15:00Z"}}}
        return [] if method == "GET" else {"html_url": "https://github.com/o/r/issues/1", "number": 1}

    assert regressions.file_issues([alert, alert], "o/r", "run", create) == ["https://github.com/o/r/issues/1"]
    assert [c[:2] for c in calls[:2]] == [("GET", "repos/o/r/issues?state=open&per_page=100"),
                                          ("GET", "repos/o/r/issues?state=all&labels=perf-regression&per_page=100")]
    assert [c[0] for c in calls] == ["GET", "GET", "GET", "GET", "POST"]
    assert calls[-1][2]["labels"] == ["nightly", "perf-regression"]
    assert "Suspect commit range" in calls[-1][2]["body"]
    assert alert["bisect_issue"] == 1


def test_bisect_uses_a_good_baseline_not_the_already_regressed_previous_night():
    alert = regressions.detect(history() + [night("20261104", 85), night("20261105", 85)])[0]
    spec = regressions.bisect_spec(alert)
    assert spec["good_sha"] == "20261103" * 5
    assert spec["bad_sha"] == "20261105" * 5
    assert spec["required_ratio"] == regressions.COHORT_RATIO
    commit_dates = {spec["good_sha"]: "2026-11-02T23:15:00Z", spec["bad_sha"]: "2026-11-04T23:45:00Z"}
    assert "ranked" not in regressions.issue_body(alert, "o/r", "run", commit_dates)


def test_affected_case_rows_link_to_the_dashboard_filtered_to_that_case():
    nights = history() + [night("20261104", 30, keys=("a", ))]
    for n in nights:
        for case in n["ops"]["flash_attn_mxfp8"]["cases"]:
            case["params"] = {"N": case["key"], "strides": "[[1,2048],[4096,1]]"}
    alert = regressions.detect(nights)[0]
    spec = regressions.bisect_spec(alert)
    commit_dates = {spec["good_sha"]: "2026-11-02T23:15:00Z", spec["bad_sha"]: "2026-11-03T23:45:00Z"}
    body = regressions.issue_body(alert, "o/r", "run", commit_dates)
    row = next(line for line in body.splitlines() if "strides=" in line)
    links = re.findall(r"\((https://facebookexperimental\.github\.io/triton/bench/#[^)]*)\)", row)
    assert len(links) == 1, row
    assert dict(parse_qsl(urlsplit(links[0]).fragment)) == {
        "tab": "trending", "platform": "mi350", "op": "flash_attn_mxfp8", "dir": "bwd", "dtype": "bf16", "case": "a",
        "in.N": "a", "in.strides": "[[1,2048],[4096,1]]"
    }


@pytest.mark.parametrize("shape", ["64x256x8", "512x256x8", "16x256x8"])
def test_affected_case_link_preserves_identity_when_input_params_are_shared(shape):
    nights = history() + [night("20261104", 30)]
    for n in nights:
        cases = n["ops"].pop("flash_attn_mxfp8")["cases"]
        n["ops"]["moe_routing"] = {"cases": cases}
        for c, size in zip(cases, ["64x256x8", "512x256x8", "16x256x8"]):
            c.update(key=f"moe_routing/gfx950/float32/{size}", dtype="fp32", direction="fwd", params={"topk": "8"})
    alert = regressions.detect(nights)[0]
    spec = regressions.bisect_spec(alert)
    body = regressions.issue_body(alert, "o/r", "run", {spec["good_sha"]: "good", spec["bad_sha"]: "bad"})
    row = next(line for line in body.splitlines() if f"case={shape}]" in line)
    links = re.findall(r"\((https://facebookexperimental\.github\.io/triton/bench/#[^)]*)\)", row)
    assert len(links) == 1
    assert dict(parse_qsl(urlsplit(links[0]).fragment)) == {
        "tab": "trending", "platform": "mi350", "op": "moe_routing", "dir": "fwd", "dtype": "fp32", "in.topk": "8",
        "case": f"moe_routing/gfx950/float32/{shape}"
    }


def test_issue_endpoint_dates_follow_the_bisected_case():
    previous = night("20261104")
    previous["ops"]["flash_attn_mxfp8"]["cases"][0]["tlx_tflops"] = 90
    current = night("20261105")
    for case, value in zip(current["ops"]["flash_attn_mxfp8"]["cases"], (65, 30, 100)):
        case["tlx_tflops"] = value
    alert = regressions.detect(history() + [previous, current])[0]
    alert["cases"].sort(key=lambda c: c["key"])
    spec = regressions.bisect_spec(alert)
    assert spec["key"] == "b" and alert["cases"][0]["good_date"] == "20261103"
    commit_dates = {spec["good_sha"]: "2026-11-03T23:15:00Z", spec["bad_sha"]: "2026-11-04T23:45:00Z"}
    bodies = []

    def api(method, path, fields=None, paginate=False):
        if "/commits/" in path:
            return {"commit": {"committer": {"date": commit_dates[path.rsplit("/", 1)[-1]]}}}
        if method == "POST":
            bodies.append(fields["body"])
            return {"html_url": "https://github.com/o/r/issues/1", "number": 1}
        return []

    regressions.file_issues([alert], "o/r", "run", api)
    body = bodies[0]
    assert "[Source nightly run](run)" in body
    assert "## Detection status" in body
    assert "## Measurement context" in body
    assert "Only one representative case is selected for bisection" in body
    assert f"git archive {spec['bad_sha']} python/test/tlx_benchmark" in body
    assert repr(spec["key"]) in body
    assert "| Endpoint | Commit | Commit date (UTC) | Benchmark date |" in body
    for role, sha, benchmark_date in (("Good", spec["good_sha"], "2026-11-04"), ("Bad", spec["bad_sha"], "2026-11-05")):
        summary = f"https://github.com/o/r/releases/download/tlx-ops-bench/{benchmark_date.replace('-', '')}.mi350.json"
        assert f"| {role} | [{sha[:8]}](https://github.com/o/r/commit/{sha}) | {commit_dates[sha]} | [{benchmark_date}]({summary}) |" in body


def test_only_new_regression_issues_queue_one_representative_bisect_job():
    alert = regressions.detect(history() + [night("20261104", 30)])[0]
    calls = []
    api = lambda method, path, fields=None: calls.append((method, path, fields))
    regressions.queue_bisects([alert], "o/r", 20, "evidence", api)
    assert calls == []
    alert.update(bisect_issue=1, bisect=regressions.bisect_spec(alert))
    other = {**alert, "bisect_issue": 2}
    regressions.queue_bisects([alert, other], "o/r", 20, "evidence", api)
    assert len(calls) == 1
    assert calls[0] == ("POST", "repos/o/r/actions/workflows/bisect-tlx-ops-regression.yml/dispatches", {
        "ref": "main", "inputs": {"source_run_id": "20", "artifact_name": "evidence", "platform": "mi350"}
    })


def test_local_replay_cannot_write_issues_without_explicit_opt_in(monkeypatch, tmp_path):
    for n in history() + [night("20261104", 30)]:
        (tmp_path / f"{n['date']}.mi350.json").write_text(json.dumps(n))
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        "sys.argv",
        ["detector", str(tmp_path), "--platform", "mi350", "--date", "20261104", "--out",
         str(output)])
    monkeypatch.setattr(regressions, "file_issues", lambda *args: pytest.fail("Unasked shared write"))
    regressions.main()
    assert len(json.loads(output.read_text())) == 1
    monkeypatch.setattr(
        "sys.argv",
        ["detector",
         str(tmp_path), "--platform", "mi350", "--date", "20261103", "--out",
         str(output), "--file-issues"])
    regressions.main()
    assert json.loads(output.read_text()) == []


def nights_of(values, mode="gpu_events", start=1):
    """Consecutive nights of one fwd mm cohort; each entry maps case key to TFLOP/s."""
    out = []
    for i, by_key in enumerate(values, start):
        date = f"202610{i:02d}"
        cases = [{
            "key": key, "params": {"N": key}, "dtype": "bf16", "direction": "fwd", "status": "ok", "tlx_tflops": value,
            "ref_tflops": 20, "notes": []
        } for key, value in by_key.items()]
        out.append({
            "schema": 2, "platform": "mi350", "date": date, "sha": date * 5, "timing":
            {"latency_mode": mode, "replicates": 1}, "ops": {"mm": {"cases": cases}}
        })
    return out


@pytest.mark.parametrize("prior_status,statuses,detectors", [
    ("ok", ("ok", "ok"), ["recent", "historical-best"]),
    ("ok", ("ok", "noisy"), ["recent"]),
    ("ok", ("noisy", "noisy", "ok"), ["recent"]),
    ("noisy", ("noisy", "noisy", "ok", "ok"), ["recent", "noise-scaled"]),
])
def test_one_episode_is_filed_once_across_detectors_and_after_a_person_closes_it(prior_status, statuses, detectors):
    baseline = history()
    for case in baseline[-1]["ops"]["flash_attn_mxfp8"]["cases"]:
        case["status"] = prior_status
    alerts = regressions.detect_all(
        baseline + [night(f"202611{day:02d}", 30, status=status) for day, status in enumerate(statuses, 4)])
    first, second = alerts[0], alerts[-1]
    assert second["detectors"] == detectors
    assert second["episodes"] == first["episodes"] and all(
        e.endswith("|gpu_events,1|20261104") for e in first["episodes"])
    posts = []

    def api(method, path, fields=None, paginate=False):
        if "/commits/" in path:
            return {"commit": {"committer": {"date": "2026-11-03T23:15:00Z"}}}
        if method == "POST":
            posts.append(fields)
            return {"html_url": "https://github.com/o/r/issues/1", "number": 1}
        if "state=all" in path and posts:
            return [{"number": 1, "state": "closed", "title": posts[0]["title"], "body": posts[0]["body"]}]
        return []

    regressions.file_issues([first], "o/r", "run", api)
    regressions.file_issues([second], "o/r", "run", api)
    assert len(posts) == 1 and second["tracked_by"] == [1]


def test_historical_best_reports_a_lasting_loss_in_one_stable_case_but_not_in_a_flapping_case():
    steady = {k: 100 for k in "bcde"}
    flapping = [100, 130, 100, 130, 100, 80, 80]
    stable = [100, 100, 100, 100, 100, 80, 80]
    alerts = regressions.detect_all(nights_of([{"a": a, "f": f, **steady} for a, f in zip(stable, flapping)]))
    assert [(a["date"], a["detectors"], [c["key"]
                                         for c in a["cases"]])
            for a in alerts] == [("20261007", ["historical-best", "noise-scaled"], ["a", "a"])]


def test_historical_best_skips_missing_nights_but_never_crosses_a_timing_mode():
    gaps = [night("20261104", status="error"), night("20261105", keys=())]
    low = [night("20261106", 80), night("20261107", 80)]
    assert [a["date"] for a in regressions.detect_best(history() + gaps + low)] == ["20261107"]
    other_mode = [night("20261106", 80, mode="wallclock"), night("20261107", 80, mode="wallclock")]
    assert regressions.detect_best(history() + gaps + other_mode) == []
    old_mode = [night(f"202610{d:02d}", v, mode="wallclock") for d, v in zip(range(20, 25), [100, 130, 100, 130, 100])]
    assert [a["date"] for a in regressions.detect_best(old_mode + history() + low)] == ["20261107"]


def test_one_fast_night_cannot_raise_the_historical_best():
    tracked = regressions.track_best(nights_of([{"a": v} for v in [100, 100, 200, 100, 100, 88]]))
    assert tracked[("mm", "fwd", "a")]["20261006"]["best"] == 100


def test_bisect_from_the_nearest_good_night_can_still_reproduce_the_loss():
    alert = regressions.detect_best(nights_of([{"a": v} for v in [100, 100, 100, 92, 92, 84, 84]]))[0]
    spec = regressions.bisect_spec(alert)
    assert (spec["good_sha"], spec["bad_sha"]) == ("20261005" * 5, "20261007" * 5)
    assert 84 / 92 <= spec["required_ratio"] < 1


def series_nights(values_by_key, statuses=None):
    """One night per index; values_by_key maps a case key to its per-night throughput."""
    count = len(next(iter(values_by_key.values())))
    statuses = statuses or ["ok"] * count
    out = []
    for i in range(count):
        date = f"202610{i + 1:02d}"
        cases = [{
            "key": key, "params": {"N": key}, "dtype": "bf16", "direction": "fwd", "status": statuses[i], "tlx_tflops":
            values[i], "ref_tflops": None, "notes": []
        } for key, values in values_by_key.items()]
        out.append({
            "schema": 2, "platform": "b200", "date": date, "sha": date * 5, "timing":
            {"latency_mode": "gpu_events", "replicates": 1}, "ops": {"norm_fwd": {"cases": cases}}
        })
    return out


def test_the_loss_threshold_scales_with_each_cases_own_noise():
    quiet = [100, 100.2, 99.9, 100.1, 100, 99.8, 100.1, 100, 94, 94]
    jittery = [100, 104, 97, 103, 96, 104, 98, 103, 94, 94]
    alerts = regressions.detect_noise(series_nights({"quiet": quiet, "jittery": jittery}))
    assert [(a["date"], [c["key"] for c in a["cases"]]) for a in alerts] == [("20261010", ["quiet"])]


def test_a_regression_that_makes_its_case_noisy_is_still_reported():
    values = [100, 100.2, 99.9, 100.1, 100, 99.8, 100.1, 100, 92, 92]
    statuses = ["ok"] * 8 + ["noisy", "noisy"]
    alerts = regressions.detect_all(series_nights({"a": values}, statuses))
    assert [(a["date"], a["detectors"]) for a in alerts] == [("20261010", ["noise-scaled", "unstable"])]


def test_detect_steps_isolates_second_plateau_without_splitting_drift_or_recurring_bands():
    stacked = [100] * 5 + [92] * 5 + [80, 80, 80]
    outlier = [100] * 5 + [92] * 5 + [80, 92, 92]
    drift = [100] * 5 + [98, 96, 94, 92, 90, 88, 86, 84]
    steps = regressions.detect_steps(series_nights({"stacked": stacked, "outlier": outlier, "drift": drift}))
    by_key = {k: [s for s in steps if s["key"] == k] for k in ("stacked", "outlier", "drift")}

    assert len(by_key["stacked"]) == 2
    first, second = by_key["stacked"]
    assert first["baseline"] == 100 and first["current"] == 92 and first["classification"] == "candidate"
    assert second["baseline"] == 92 and second["initial_baseline"] == 100 and second["current"] == 80
    assert second["good_date"] in {"20261006", "20261007", "20261008", "20261009", "20261010"}
    assert len(by_key["outlier"]) == 1
    assert len(by_key["drift"]) == 1

    recurring = [100, 100, 92, 92, 100, 100, 92, 92] + [100] * 5 + [92, 92]
    rec_steps = regressions.detect_steps(series_nights({"bimodal": recurring}))
    assert len(rec_steps) == 1 and rec_steps[0]["classification"] == "recurring_low"

    # A 3.5% drop with mild -1.8% prior wobbles stays a candidate because tolerance scales below half the gap.
    small_drop = [100, 98.2, 100, 98.2, 100] + [100] * 5 + [96.5, 96.5]
    small_steps = regressions.detect_steps(series_nights({"small": small_drop}))
    assert len(small_steps) == 1 and small_steps[0]["classification"] == "candidate"
