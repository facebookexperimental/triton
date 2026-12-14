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


def test_recurring_oscillation_skips_gpu_and_escalation_until_exceeding_prior_streak():

    def history_night(date, osc_val, steady_val):
        return {
            "schema": 2,
            "platform": "h100",
            "date": date,
            "sha": "a" * 40,
            "timing": {"latency_mode": "gpu_events", "replicates": 1},
            "ops": {
                "addmm": {
                    "cases": [
                        {
                            "key": "osc", "direction": "fwd", "status": "noisy", "tlx_tflops": osc_val, "tlx_p50":
                            osc_val
                        },
                        {
                            "key": "steady", "direction": "fwd", "status": "noisy", "tlx_tflops": steady_val, "tlx_p50":
                            steady_val
                        },
                    ]
                }
            },
        }

    # `osc` bounced 0.225 -> 0.205 (max streak 2) -> 0.225 -> 0.205 -> 0.225; `steady` never dropped before.
    osc_vals = [0.225, 0.205, 0.205, 0.225, 0.205, 0.225, 0.225]
    nights = [history_night(f"202612{d:02d}", v, 5.4) for d, v in enumerate(osc_vals, start=6)]

    c_osc = _case("osc", onset="20261213", baseline=0.225, current=0.205)
    c_steady = _case("steady", onset="20261213", baseline=5.4, current=5.1)
    ledger = ledger_mod.empty_ledger("h100")

    # Day 1 & Day 2: `osc` stays observe_recurring (0 GPU dispatches, 0 escalations); `steady` dispatches immediately.
    ledger, disp1 = ledger_mod.ingest(ledger, [_alert("20261214", "b" * 40, [c_osc, c_steady], op="addmm")], budget=6,
                                      nights=nights)
    assert [s["key"] for s in disp1] == ["steady"]
    osc_id = next(k for k in ledger["steps"] if "|osc|" in k)
    assert ledger["steps"][osc_id]["status"] == "observe_recurring"

    ledger, disp2 = ledger_mod.ingest(ledger, [_alert("20261215", "b" * 40, [c_osc], op="addmm")], budget=6,
                                      nights=nights)
    assert disp2 == [] and ledger["steps"][osc_id]["status"] == "observe_recurring"
    assert ledger_mod.reconcile_and_file(ledger, "o/r", "https://example/run", api=lambda *a, **k: [],
                                         escalation_nights=2) == []

    # Day 3 exceeds prior max_low_run (2) -> escape hatch promotes `osc` to queued for verification.
    ledger, disp3 = ledger_mod.ingest(ledger, [_alert("20261216", "b" * 40, [c_osc], op="addmm")], budget=6,
                                      nights=nights)
    assert [s["key"] for s in disp3] == ["osc"]
    assert ledger["steps"][osc_id]["status"] == "queued"


def test_expired_queued_lease_recovers_with_new_attempt_and_rejects_late_worker():
    ledger = ledger_mod.empty_ledger("h100")
    alert = _alert("20261120", "b" * 40, [_case("stuck")])
    ledger, [sp1] = ledger_mod.ingest(ledger, [alert], budget=1, max_retries=1, now="2026-11-20T01:00:00Z",
                                      lease_hours=12)
    assert sp1["attempt"] == 1

    ledger, disp_soon = ledger_mod.ingest(ledger, [alert], budget=1, max_retries=1, now="2026-11-20T06:00:00Z",
                                          lease_hours=12)
    assert disp_soon == []

    # First lease expiry transitions to inconclusive and consumes the 1 retry (attempt 2); late attempt 1 is rejected.
    ledger, [sp2] = ledger_mod.ingest(ledger, [alert], budget=1, max_retries=1, now="2026-11-20T14:00:00Z",
                                      lease_hours=12)
    assert sp2["attempt"] == 2
    assert ledger_mod.record_verification(ledger, sp1["step_id"], 1, {"status": "reproduced", "ratio": 0.8}) is False

    # Second lease expiry exhausts retries -> stays inconclusive so reconcile_and_file escalates without renewing.
    for day in ("20261121", "20261122", "20261123", "20261124"):
        ledger, disp_after = ledger_mod.ingest(ledger, [_alert(day, "b" * 40, [_case("stuck")])], budget=1,
                                               max_retries=1, now=f"2026-11-{day[-2:]}T14:00:00Z", lease_hours=12)
        assert disp_after == []
    assert ledger["steps"][sp1["step_id"]]["status"] == "inconclusive"


def test_cross_night_round_robin_cursor_serves_overflow_ops_first_next_night():
    ledger = ledger_mod.empty_ledger("h100")
    alerts = [_alert("20261121", "b" * 40, [_case(f"c{j}") for j in range(3)], op=f"op{i:02d}") for i in range(8)]
    ledger, night1 = ledger_mod.ingest(ledger, alerts, budget=6, now="2026-11-21T01:00:00Z")
    assert [s["op"] for s in night1] == ["op00", "op01", "op02", "op03", "op04", "op05"]

    ledger, night2 = ledger_mod.ingest(ledger, [], budget=6, now="2026-11-22T01:00:00Z")
    assert [s["op"] for s in night2[:2]] == ["op06", "op07"]


def test_update_remote_ledger_retries_cas_conflict_and_batches_single_representative_followup():
    import base64
    import json
    import subprocess

    remote = {"branch": False, "sha": None, "content": None, "conflict_once": True, "large_blob": False}
    gh_issues, posts = [], []

    def api(method, path, fields=None, paginate=False):
        if method == "GET" and path.endswith("/git/ref/heads/tlx-ops-bench-state"):
            if not remote["branch"]:
                raise subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 404 Not Found")
            return {"ref": "refs/heads/tlx-ops-bench-state"}
        if method == "POST" and path.endswith(("/git/blobs", "/git/trees", "/git/commits")):
            return {"sha": "1" * 40}
        if method == "POST" and path.endswith("/git/refs"):
            remote["branch"] = True
            return {"ref": fields["ref"]}
        if method == "GET" and "/contents/ledger.h100.json" in path:
            if remote["content"] is None:
                raise subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 404 Not Found")
            if remote["large_blob"]:
                return {"sha": remote["sha"], "content": "", "encoding": "none"}
            return {"sha": remote["sha"], "content": remote["content"]}
        if method == "GET" and "/git/blobs/" in path:
            return {"sha": remote["sha"], "content": remote["content"], "encoding": "base64"}
        if method == "PUT" and "/contents/ledger.h100.json" in path:
            if remote["sha"] is not None and fields.get("sha") != remote["sha"]:
                raise subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 409 Conflict")
            if remote["conflict_once"] and remote["sha"] is not None:
                remote["conflict_once"] = False
                raise subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 409 Conflict")
            remote["sha"] = f"sha-{len(posts)}-{len(fields['content'])}"
            remote["content"] = fields["content"]
            return {"content": {"sha": remote["sha"]}}
        if method == "GET" and "/issues?" in path:
            return list(gh_issues)
        if method == "GET" and "/commits/" in path:
            return {"commit": {"committer": {"date": "2026-11-21T00:00:00Z"}}}
        if method == "POST" and path.endswith("/issues"):
            posts.append(fields)
            row = {
                "number": 900 + len(posts), "state": "open", "html_url":
                f"https://github.com/o/r/issues/{900 + len(posts)}", **fields
            }
            gh_issues.append(row)
            return row
        raise AssertionError((method, path))

    alert = _alert("20261121", "b" * 40, [_case("fa0"), _case("fa1"), _case("fa2")], op="flash_attn_varlen")
    _, specs = ledger_mod.update_remote_ledger(
        "o/r", "h100", lambda l: ledger_mod.ingest(l, [alert], budget=6, now="2026-11-21T01:00:00Z")[1], api=api)
    assert len(specs) == 3

    # Verify >1 MB Contents API fallback to git/blobs/{sha}.
    remote["large_blob"] = True
    fetched, _ = ledger_mod.fetch_remote_ledger("o/r", "h100", api=api)
    assert len(fetched["steps"]) == 3
    remote["large_blob"] = False

    results = [{
        "verify_only": True,
        "step_id": sp["step_id"],
        "attempt": sp["attempt"],
        "status": "reproduced",
        "op": sp["op"],
        "key": sp["key"],
        "good_sha": sp["good_sha"],
        "bad_sha": sp["bad_sha"],
        "good_tflops": 380.0,
        "bad_tflops": 300.0,
        "ratio": 300.0 / 380.0,
        "required_ratio": 0.92,
    } for sp in specs]
    results.append({**results[0], "attempt": 99})
    ir_briefs = {("flash_attn_varlen", "fa0", "a" * 40, "b" * 40): "Endpoint IR comparison: 1 of 1 changed."}

    _, outcome = ledger_mod.remote_reconcile_and_file("o/r", "h100", "https://example/run/1", owner_id="run-1",
                                                      batch_id="batch-A", api=api, results=results, ir_briefs=ir_briefs,
                                                      now="2026-11-21T02:00:00Z")
    assert len(posts) == 1
    assert len(outcome["followups"]) == 1 and outcome["followups"][0]["issue_number"] == 901
    assert "Only the representative case is bisected automatically" in posts[0]["body"]
    assert "Endpoint IR comparison: 1 of 1 changed." in posts[0]["body"]

    # Another batch (batch-B) must NOT steal batch-A's unacked pending follow-up.
    _, other_batch = ledger_mod.remote_reconcile_and_file("o/r", "h100", "https://example/run/2", owner_id="run-B",
                                                          batch_id="batch-B", api=api, results=[],
                                                          existing_bisect_issues=(), now="2026-11-21T02:02:00Z")
    assert other_batch["followups"] == []

    # Crash before saving artifact: rerun with empty existing_bisect_issues recovers the exact follow-up without
    # re-filing; once acked (existing_bisect_issues=[901]), pending_followups drains to {}.
    _, crash_recovery = ledger_mod.remote_reconcile_and_file("o/r", "h100", "https://example/run/1",
                                                             owner_id="run-1-retry", batch_id="batch-A", api=api,
                                                             results=results, ir_briefs=ir_briefs,
                                                             existing_bisect_issues=(), now="2026-11-21T02:05:00Z")
    assert crash_recovery["accepted"] == [] and len(posts) == 1
    assert len(crash_recovery["followups"]) == 1 and crash_recovery["followups"][0]["issue_number"] == 901

    _, acked = ledger_mod.remote_reconcile_and_file("o/r", "h100", "https://example/run/1", owner_id="run-2",
                                                    batch_id="batch-A", api=api, results=results, ir_briefs=ir_briefs,
                                                    existing_bisect_issues=[901], now="2026-11-21T02:10:00Z")
    assert acked == {"accepted": [], "filed": [], "followups": []} and len(posts) == 1
    saved = json.loads(base64.b64decode(remote["content"]))
    assert saved["pending_followups"] == {} and saved["acked_followups"] == [901] and saved["filing_claims"] == {}

    # Crash between POST and phase-2 commit: a later reporter recovers via marker AND still emits the follow-up.
    alert2 = _alert("20261125", "d" * 40, [_case("mm_rec", onset="20261125", good_sha="c" * 40)], op="mm")
    _, [sp_rec] = ledger_mod.update_remote_ledger(
        "o/r", "h100", lambda l: ledger_mod.ingest(l, [alert2], budget=1, now="2026-11-25T01:00:00Z")[1], api=api)
    gh_issues.append({
        "number": 950,
        "state": "open",
        "title": "[perf-regression] h100 / mm / fwd",
        "body": f"<!-- tlx-perf-episode: {sp_rec['step_id']} -->",
    })
    res_rec = [{
        "verify_only": True,
        "step_id": sp_rec["step_id"],
        "attempt": sp_rec["attempt"],
        "status": "reproduced",
        "op": "mm",
        "key": "mm_rec",
        "good_sha": "c" * 40,
        "bad_sha": "d" * 40,
        "good_tflops": 100.0,
        "bad_tflops": 80.0,
        "ratio": 0.8,
        "required_ratio": 0.92,
    }]
    _, recovered = ledger_mod.remote_reconcile_and_file("o/r", "h100", "https://example/run/3", owner_id="run-3",
                                                        batch_id="batch-C", api=api, results=res_rec,
                                                        now="2026-11-25T02:00:00Z")
    assert len(posts) == 1
    assert len(recovered["followups"]) == 1 and recovered["followups"][0]["issue_number"] == 950
