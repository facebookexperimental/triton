import pytest

import tlx_ops_bench_ledger as ledger_mod
import tlx_ops_bench_regressions as regressions


def _alert(date, sha, cases, *, op="mm", direction="fwd", platform="h100"):
    return {
        "platform": platform,
        "op": op,
        "direction": direction,
        "date": date,
        "sha": sha,
        "reasons": ["noise-scaled"],
        "median_ratio": min(c["ratio"] for c in cases),
        "compared": len(cases),
        "reported_cases": len(cases),
        "space": "heuristic",
        "required_ratio": 0.92,
        "confirmation_date": None,
        "environment": {"timing": {"latency_mode": "gpu_events", "replicates": 1}},
        "cases": cases,
    }


def _case(key, *, onset="20261120", good_sha="a" * 40, baseline=100.0, current=85.0):
    return {
        "key": key,
        "params": {"M": key},
        "dtype": "fp16",
        "baseline": baseline,
        "current": current,
        "ratio": current / baseline,
        "baseline_dates": ["20261115", "20261116", "20261117", "20261118", "20261119"],
        "baseline_sha": good_sha,
        "good_sha": good_sha,
        "good_date": "20261119",
        "reference_before": 100.0,
        "reference_now": 100.0,
        "previous_environment": {"timing": {"latency_mode": "gpu_events", "replicates": 1}},
        "onset": onset,
        "required_ratio": 0.92,
        "detector": "noise-scaled",
    }


def test_ledger_preserves_pending_overflow_and_ignores_unmarked_title_matches():
    ledger = ledger_mod.empty_ledger("h100")
    cases = [_case(f"c{i:02d}") for i in range(20)]
    alert = _alert("20261121", "b" * 40, cases)
    unmarked = [{"number": 99, "title": regressions.issue_title(alert), "body": "Legacy issue without marker"}]

    ledger, dispatched = ledger_mod.ingest(ledger, [alert], budget=6, existing_issues=unmarked)
    assert len(dispatched) == 6
    statuses = [e["status"] for e in ledger["steps"].values()]
    assert statuses.count("queued") == 6
    assert statuses.count("pending") == 14

    # Re-ingesting the same night or a newer SHA does not overwrite frozen specs or double-dispatch.
    later = _alert("20261122", "c" * 40, cases)
    ledger, again = ledger_mod.ingest(ledger, [later], budget=6)
    assert len(again) == 6
    assert {s["key"] for s in dispatched}.isdisjoint({s["key"] for s in again})
    for step in dispatched:
        assert ledger["steps"][step["step_id"]]["spec"]["bad_sha"] == "b" * 40


def test_stale_worker_is_rejected_and_not_reproduced_preserves_measured_ratio():
    ledger = ledger_mod.empty_ledger("h100")
    alert = _alert("20261121", "b" * 40, [_case("c1")])
    ledger, [spec1] = ledger_mod.ingest(ledger, [alert], budget=6, max_retries=1)
    assert spec1["attempt"] == 1
    assert ledger_mod.record_verification(ledger, spec1["step_id"], 1, {"status": "inconclusive", "reason": "noisy"})

    ledger, [spec2] = ledger_mod.ingest(ledger, [alert], budget=6, max_retries=1)
    assert spec2["attempt"] == 2
    assert not ledger_mod.record_verification(ledger, spec1["step_id"], 1, {"status": "reproduced"})
    assert ledger["steps"][spec1["step_id"]]["status"] == "queued"

    measured = {
        "status": "not_reproduced", "good_tflops": 100.0, "bad_tflops": 95.0, "ratio": 0.95, "required_ratio": 0.92,
        "reason": "regression not reproduced: bad/good 0.950 > required 0.920"
    }
    assert ledger_mod.record_verification(ledger, spec1["step_id"], 2, measured)
    entry = ledger["steps"][spec1["step_id"]]
    assert entry["status"] == "not_reproduced" and entry["verification"]["ratio"] == 0.95


def test_reconcile_recovers_after_crash_and_escalates_persistent_unverified_drops():
    ledger = ledger_mod.empty_ledger("h100")
    c_repro = _case("repro")
    c_fresh = _case("fresh")
    c_persist = _case("persist")
    c_norepro = _case("norepro")
    alert = _alert("20261121", "b" * 40, [c_repro, c_fresh, c_persist, c_norepro])
    ledger, dispatched = ledger_mod.ingest(ledger, [alert], budget=4, max_retries=0)
    by_key = {s["key"]: s for s in dispatched}
    ledger_mod.record_verification(
        ledger, by_key["repro"]["step_id"], 1, {
            "status": "reproduced", "good_tflops": 100.0, "bad_tflops": 85.0, "ratio": 0.85, "required_ratio": 0.92,
            "run_url": "https://example/run/1", "ir_brief": "Endpoint IR comparison: 1 of 1 changed."
        })
    ledger_mod.record_verification(
        ledger, by_key["fresh"]["step_id"], 1, {
            "status": "reproduced", "good_tflops": 100.0, "bad_tflops": 82.0, "ratio": 0.82, "required_ratio": 0.92,
            "run_url": "https://example/run/2", "ir_brief":
            "Endpoint IR comparison: 1 of 1 kernel specializations changed."
        })
    ledger_mod.record_verification(ledger, by_key["persist"]["step_id"], 1,
                                   {"status": "inconclusive", "reason": "noisy"})
    ledger_mod.record_verification(ledger, by_key["norepro"]["step_id"], 1, {"status": "not_reproduced", "ratio": 1.0})

    for day in ("20261122", "20261123", "20261124", "20261125"):
        ledger_mod.ingest(ledger, [_alert(day, "c" * 40, [c_persist])], budget=4, max_retries=0)

    # Simulate an existing issue whose number was never written back to the ledger after a crash.
    github_issues = [{
        "number": 500, "title": "[perf-regression] h100 / mm / fwd", "body":
        f"<!-- tlx-perf-episode: {by_key['repro']['step_id']} -->"
    }]
    posts = []

    def api(method, path, fields=None, paginate=False):
        if method == "GET" and "/issues?" in path:
            return list(github_issues)
        if method == "GET" and "/commits/" in path:
            return {"commit": {"committer": {"date": "2026-11-21T00:00:00Z"}}}
        if method == "POST" and path.endswith("/issues"):
            posts.append(fields)
            created = {
                "number": 500 + len(posts), "html_url": f"https://github.com/o/r/issues/{500 + len(posts)}", **fields
            }
            github_issues.append(created)
            return created
        raise AssertionError((method, path))

    filed = ledger_mod.reconcile_and_file(ledger, "o/r", "https://example/nightly/1", api=api, escalation_nights=5)
    assert ledger["steps"][by_key["repro"]["step_id"]]["issue_number"] == 500
    assert ledger["steps"][by_key["fresh"]["step_id"]]["issue_kind"] == "perf-regression"
    assert ledger["steps"][by_key["persist"]["step_id"]]["issue_kind"] == "unattributed"
    assert ledger["steps"][by_key["norepro"]["step_id"]]["issue_number"] is None
    assert len(posts) == 2 and len(filed) == 2
    fresh_post = next(p for p in posts if by_key["fresh"]["step_id"] in p["body"])
    assert "## Same-GPU verification" in fresh_post["body"]
    assert "Endpoint IR comparison: 1 of 1 kernel specializations changed." in fresh_post["body"]
    assert ledger_mod.reconcile_and_file(ledger, "o/r", "https://example/nightly/2", api=api, escalation_nights=5) == []


def test_round_robin_prevents_op_starvation_and_groups_same_range_reproduced_steps():
    ledger = ledger_mod.empty_ledger("h100")
    fa_alert = _alert("20261121", "b" * 40, [_case(f"fa{i:02d}") for i in range(25)], op="flash_attn_varlen")
    mm_alert = _alert("20261121", "b" * 40, [_case("mm0"), _case("mm1")], op="mm")
    addmm_alert = _alert("20261121", "b" * 40, [_case("am0")], op="addmm")

    ledger, dispatched = ledger_mod.ingest(ledger, [fa_alert, mm_alert, addmm_alert], budget=6)
    ops = [s["op"] for s in dispatched]
    assert ops.count("addmm") == 1 and ops.count("mm") == 2 and ops.count("flash_attn_varlen") == 3

    # Mark all 3 flash_attn_varlen cases reproduced in the same good/bad range -> 1 grouped issue.
    fa_specs = [s for s in dispatched if s["op"] == "flash_attn_varlen"]
    for sp in fa_specs:
        ledger_mod.record_verification(
            ledger, sp["step_id"], sp["attempt"], {
                "status": "reproduced", "good_tflops": 380.0, "bad_tflops": 300.0, "ratio": 300.0 / 380.0,
                "required_ratio": 0.92, "run_url": "https://example/run/10"
            })

    # Add a separate flash_attn_varlen step with a different range -> must NOT be blocked by title.
    second_range = _alert("20261125", "d" * 40, [_case("fa_other", onset="20261125", good_sha="c" * 40)],
                          op="flash_attn_varlen")
    ledger, [sp_other] = ledger_mod.ingest(ledger, [second_range], budget=1)
    # Force-verify the second range step directly to test separate-range filing.
    other_id = next(k for k in ledger["steps"] if "|fa_other|" in k)
    ledger["steps"][other_id].update(status="queued", attempt=1)
    ledger_mod.record_verification(
        ledger, other_id, 1,
        {"status": "reproduced", "good_tflops": 300.0, "bad_tflops": 240.0, "ratio": 0.80, "required_ratio": 0.92})

    github_issues, posts = [], []

    def api(method, path, fields=None, paginate=False):
        if method == "GET" and "/issues?" in path:
            return list(github_issues)
        if method == "GET" and "/commits/" in path:
            return {"commit": {"committer": {"date": "2026-11-21T00:00:00Z"}}}
        if method == "POST" and path.endswith("/issues"):
            posts.append(fields)
            created = {
                "number": 700 + len(posts), "html_url": f"https://github.com/o/r/issues/{700 + len(posts)}", **fields
            }
            github_issues.append(created)
            return created
        raise AssertionError((method, path))

    filed = ledger_mod.reconcile_and_file(ledger, "o/r", "https://example/nightly/10", api=api)
    assert len(posts) == 2 and len(filed) == 2
    grouped_post = next(p for p in posts if fa_specs[0]["step_id"] in p["body"])
    for sp in fa_specs:
        assert f"<!-- tlx-perf-episode: {sp['step_id']} -->" in grouped_post["body"]
    assert "Only the representative case is bisected automatically" in grouped_post["body"]
    assert len({ledger["steps"][sp["step_id"]]["issue_number"] for sp in fa_specs}) == 1
    assert ledger["steps"][other_id]["issue_number"] != ledger["steps"][fa_specs[0]["step_id"]]["issue_number"]

    # A fourth case verified on a later night for the exact same good/bad range links to the open grouped issue.
    next_id = next(k for k, e in ledger["steps"].items() if e["op"] == "flash_attn_varlen" and e["status"] == "pending")
    ledger["steps"][next_id].update(status="queued", attempt=1)
    ledger_mod.record_verification(ledger, next_id, 1, {
        "status": "reproduced", "good_tflops": 380.0, "bad_tflops": 300.0, "ratio": 300.0 / 380.0, "required_ratio":
        0.92
    })
    assert ledger_mod.reconcile_and_file(ledger, "o/r", "https://example/nightly/11", api=api) == []
    assert ledger["steps"][next_id]["issue_number"] == ledger["steps"][fa_specs[0]["step_id"]]["issue_number"]
