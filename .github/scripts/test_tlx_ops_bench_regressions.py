import copy
import json
import re
from urllib.parse import parse_qsl, urlsplit

import pytest

import tlx_ops_bench_regressions as regressions
from tlx_ops_bench_changes import changes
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


def test_opposite_changes_survive_a_flat_geomean_and_keep_their_original_baseline():
    nights = nights_of([{"a": 100, "b": 100, "old": 500}, {"a": 125, "b": 80, "new": 1}, {"a": 120, "b": 82}])
    first, = changes(nights, "20261002")
    again, = changes(nights, "20261003")
    assert first["date"] == again["date"] == "20261002"
    assert again["cohort"]["ratio"] == pytest.approx(1)
    assert again["dropped_keys"] == ["old"]
    assert {draft["kind"]: draft["case_keys"]
            for draft in again["annotation_drafts"]} == {"improvement": ["a"], "regression": ["b"]}
    assert all("pr" not in draft for draft in again["annotation_drafts"])
    assert {c["key"]: (c["change"], c["state"])
            for c in again["cases"]} == {"a": ("lift", "held"), "b": ("regression", "held")}


def test_nonfinite_references_do_not_drop_valid_tlx_changes():
    nights = nights_of([{"a": 100, "b": 100}, {"a": 120, "b": 80}])
    nights[0]["ops"]["mm"]["cases"][0]["ref_tflops"] = float("nan")
    nights[1]["ops"]["mm"]["cases"][1]["ref_tflops"] = float("inf")
    event, = json.loads(json.dumps(changes(nights, "20261002"), allow_nan=False))
    assert {c["key"]: (c["change"], c["reference_before"], c["reference_after"])
            for c in event["cases"]} == {"a": ("lift", None, 20), "b": ("regression", 20, None)}


def test_a_missing_or_noisy_input_cannot_confirm_the_original_cohort():
    nights = nights_of([{"a": 100, "b": 100}, {"a": 110, "b": 110}, {"a": 110}])
    nights[-1]["ops"]["mm"]["cases"][0]["status"] = "noisy"
    event, = changes(nights, "20261003")
    assert event["cohort"]["state"] == "uncertain"
    assert all(c["state"] == "uncertain" for c in event["cases"])


@pytest.mark.parametrize("outlier", [80, 125])
def test_a_return_to_baseline_after_one_outlier_does_not_get_a_draft(outlier):
    nights = nights_of([{"a": v} for v in (100, 100, 100, outlier, 100, 100)])
    event, = changes(nights, "20261006")
    assert not event["annotation_drafts"]
    assert regressions.detect_all(nights) == []


def test_cache_flush_switch_cannot_start_or_confirm_a_change():
    nights = nights_of([{"a": v} for v in (100, 120, 150)])
    for night, flush in zip(nights, ("write", "write", "read")):
        night["cache_flush"] = flush
    event, = changes(nights, "20261003")
    assert event["date"] == "20261002"
    assert event["cohort"]["state"] == "uncertain"
    assert not event["annotation_drafts"]


def test_timing_and_search_space_boundaries_cannot_confirm_a_change():
    nights = nights_of([{"a": v} for v in (100, 120, 150)])
    nights[-1]["timing"]["replicates"] = 3
    event, = changes(nights, "20261003")
    assert event["cohort"]["state"] == "uncertain"
    nights[0]["ops"]["mm"]["space"] = "full"
    assert not changes(nights, "20261003")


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
